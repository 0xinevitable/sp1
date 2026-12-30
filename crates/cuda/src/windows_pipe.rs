//! Adapted from hemilabs/sp1 c5de571e, crates/cuda/src/transport.rs (MIT).
use std::{io, path::Path};
use tokio::net::windows::named_pipe::{
    NamedPipeClient as ClientStream, NamedPipeServer, ServerOptions,
};

pub fn bind(path: &Path) -> io::Result<NamedPipeServer> {
    let mut options = ServerOptions::new();
    options.first_pipe_instance(true).reject_remote_clients(true);
    pipe_security::Descriptor::for_this_user()?.create(&options, path)
}

/// The id of the process serving the pipe `stream` is connected to.
#[cfg(windows)]
pub fn server_process_id(stream: &ClientStream) -> io::Result<u32> {
    use std::os::windows::io::AsRawHandle;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetNamedPipeServerProcessId(pipe: *mut std::ffi::c_void, server_pid: *mut u32) -> i32;
    }
    let mut pid = 0u32;
    // SAFETY: `stream` owns a valid pipe handle for the call; `pid` is a local it fills in.
    if unsafe { GetNamedPipeServerProcessId(stream.as_raw_handle(), &mut pid) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(pid)
}

pub(crate) mod pipe_security {
    use std::{ffi::c_void, io, path::Path, ptr};
    use tokio::net::windows::named_pipe::{NamedPipeServer, ServerOptions};

    const TOKEN_QUERY: u32 = 0x0008;
    /// `TokenUser`, of `TOKEN_INFORMATION_CLASS`.
    const TOKEN_USER: u32 = 1;
    const SDDL_REVISION_1: u32 = 1;

    #[link(name = "advapi32")]
    extern "system" {
        fn OpenProcessToken(process: *mut c_void, access: u32, token: *mut *mut c_void) -> i32;
        fn GetTokenInformation(
            token: *mut c_void,
            class: u32,
            information: *mut c_void,
            length: u32,
            needed: *mut u32,
        ) -> i32;
        fn ConvertSidToStringSidW(sid: *mut c_void, string: *mut *mut u16) -> i32;
        fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl: *const u16,
            revision: u32,
            descriptor: *mut *mut c_void,
            size: *mut u32,
        ) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn CloseHandle(handle: *mut c_void) -> i32;
        fn LocalFree(memory: *mut c_void) -> *mut c_void;
    }

    /// `SECURITY_ATTRIBUTES`.
    #[repr(C)]
    struct SecurityAttributes {
        length: u32,
        descriptor: *mut c_void,
        inherit_handle: i32,
    }

    /// `TOKEN_USER`: a `SID_AND_ATTRIBUTES`, whose SID follows it in the same buffer.
    #[repr(C)]
    struct TokenUser {
        sid: *mut c_void,
        attributes: u32,
    }

    /// The descriptor, in the security descriptor definition language, of a pipe that only the
    /// user with the SID `user` and the system may open: a protected list of two entries, each
    /// granting every right to a pipe (`FA`), the system's (`SY`) and the user's.
    pub(crate) fn sddl(user: &str) -> String {
        format!("D:P(A;;FA;;;SY)(A;;FA;;;{user})")
    }

    /// The SID of the user this process runs as, as a string (`S-1-5-21-...`).
    pub(crate) fn this_user_sid() -> io::Result<String> {
        let mut token = ptr::null_mut();
        // SAFETY: the pseudo-handle of this process is always valid; `token` is a local the call
        // fills in.
        if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) } == 0 {
            return Err(io::Error::last_os_error());
        }
        // A `TOKEN_USER` and the longest SID there is (68 bytes) fit, aligned for the pointer the
        // structure starts with.
        let mut user = [0u64; 16];
        let mut needed = 0u32;
        // SAFETY: `token` is the handle just opened; the buffer is `user`, of the length given.
        let read = unsafe {
            GetTokenInformation(
                token,
                TOKEN_USER,
                user.as_mut_ptr().cast(),
                std::mem::size_of_val(&user) as u32,
                &mut needed,
            )
        };
        let read = if read == 0 { Err(io::Error::last_os_error()) } else { Ok(()) };
        // SAFETY: `token` is a handle this function opened and has not closed.
        unsafe { CloseHandle(token) };
        read?;
        let mut string = ptr::null_mut();
        // SAFETY: the buffer starts with the `TOKEN_USER` the call above wrote, whose `sid`
        // points into the same buffer; `string` is a local the call fills in.
        let sid = unsafe { (*user.as_ptr().cast::<TokenUser>()).sid };
        if unsafe { ConvertSidToStringSidW(sid, &mut string) } == 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: the call returned a NUL-terminated string, read up to its NUL and then freed
        // as its documentation says, once.
        let sid = unsafe {
            let mut len = 0;
            while *string.add(len) != 0 {
                len += 1;
            }
            let sid = String::from_utf16_lossy(std::slice::from_raw_parts(string, len));
            LocalFree(string.cast());
            sid
        };
        Ok(sid)
    }

    /// A security descriptor for the server's pipe: [`sddl`] for the user this process runs as.
    ///
    /// Self-relative, so one block of memory with no pointer in it, kept here as words for its
    /// alignment: nothing to free, and it may move with the listener that holds it.
    pub(crate) struct Descriptor(Vec<u64>);

    impl Descriptor {
        /// The descriptor for the user this process runs as.
        pub(crate) fn for_this_user() -> io::Result<Self> {
            let sddl: Vec<u16> = sddl(&this_user_sid()?).encode_utf16().chain([0]).collect();
            let mut descriptor = ptr::null_mut();
            let mut size = 0u32;
            // SAFETY: `sddl` is NUL-terminated; the other two are locals the call fills in.
            let converted = unsafe {
                ConvertStringSecurityDescriptorToSecurityDescriptorW(
                    sddl.as_ptr(),
                    SDDL_REVISION_1,
                    &mut descriptor,
                    &mut size,
                )
            };
            if converted == 0 {
                return Err(io::Error::last_os_error());
            }
            let mut words = vec![0u64; (size as usize).div_ceil(8)];
            // SAFETY: the call returned a self-relative descriptor of `size` bytes, which fit in
            // `words`; it is freed as its documentation says, once, after the copy.
            unsafe {
                ptr::copy_nonoverlapping(
                    descriptor.cast::<u8>(),
                    words.as_mut_ptr().cast::<u8>(),
                    size as usize,
                );
                LocalFree(descriptor);
            }
            Ok(Self(words))
        }

        /// Creates an instance of the pipe at `path` with `options` and this descriptor. The
        /// first instance decides who may open the pipe; later ones are given the same.
        pub(crate) fn create(
            &self,
            options: &ServerOptions,
            path: &Path,
        ) -> io::Result<NamedPipeServer> {
            let mut attributes = SecurityAttributes {
                length: std::mem::size_of::<SecurityAttributes>() as u32,
                descriptor: self.0.as_ptr().cast_mut().cast(),
                inherit_handle: 0,
            };
            // SAFETY: `attributes` is a `SECURITY_ATTRIBUTES` that lives through the call, and
            // its descriptor is this one's, which the call only reads.
            unsafe {
                options
                    .create_with_security_attributes_raw(path, ptr::addr_of_mut!(attributes).cast())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[test]
    fn local_pipe_preserves_frames_and_identifies_server() {
        tokio::runtime::Builder::new_current_thread().enable_io().build().unwrap().block_on(
            async {
                let pid = std::process::id();
                let path = crate::client::pipe_path(pid, u32::MAX);
                let mut server = bind(&path).unwrap();
                assert!(bind(&path).is_err());
                let mut client =
                    tokio::net::windows::named_pipe::ClientOptions::new().open(&path).unwrap();
                server.connect().await.unwrap();
                assert_eq!(server_process_id(&client).unwrap(), pid);
                client.write_all(b"ping").await.unwrap();
                let mut bytes = [0; 4];
                server.read_exact(&mut bytes).await.unwrap();
                assert_eq!(&bytes, b"ping");
                server.write_all(b"pong").await.unwrap();
                client.read_exact(&mut bytes).await.unwrap();
                assert_eq!(&bytes, b"pong");
            },
        );
    }
}
