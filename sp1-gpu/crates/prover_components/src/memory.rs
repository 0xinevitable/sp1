//! CUDA-independent policy so the device admission boundaries can be tested on any host.
const GIB: usize = 1 << 30;

#[derive(Debug, PartialEq)]
pub(super) struct CorePlan {
    pub shard_size: usize,
    pub elements: u64,
    pub recompute: bool,
    pub drop_ldes: bool,
}

pub(super) fn plan(
    total: usize,
    full_size: bool,
    default_elements: u64,
    profile: Option<&str>,
) -> Result<CorePlan, &'static str> {
    let device_gib = total.div_ceil(GIB);
    match profile {
        Some("low") => {
            // Allow the small difference between nominal capacity and CUDA's reported total.
            if device_gib < 8 {
                return Err("experimental low profile requires an 8 GiB-class GPU or larger");
            }
            Ok(CorePlan {
                shard_size: 1 << 21,
                elements: 1 << 26,
                recompute: true,
                drop_ldes: true,
            })
        }
        None | Some("default") => {
            // Preserve the upstream memory-class adjustment and full-size override.
            let class = device_gib + 4;
            if class < 24 {
                return Err("unsupported GPU memory: default profile requires a 24 GB-class GPU");
            }
            let compact = class <= 30;
            let elements = if compact && !full_size {
                default_elements - (1 << 26) - (1 << 25) - (1 << 24)
            } else {
                default_elements
            };
            Ok(CorePlan {
                shard_size: 1 << 24,
                elements,
                recompute: false,
                drop_ldes: compact && full_size,
            })
        }
        _ => Err("SP1_GPU_MEMORY_PROFILE must be default or low"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEFAULT: u64 = 384 << 20;

    #[test]
    fn nominal_eight_gib_needs_explicit_opt_in() {
        let total = 8187 << 20;
        assert!(plan(total, false, DEFAULT, None).is_err());
        assert!(plan(total, false, DEFAULT, Some("lo")).is_err());
        assert!(plan(7 * GIB, false, DEFAULT, Some("low")).is_err());
        let low = plan(total, true, DEFAULT, Some("low")).unwrap();
        assert_eq!(low.elements, 64 << 20);
        assert!(low.recompute && low.drop_ldes);
        assert_eq!(low, plan(total, false, DEFAULT, Some("low")).unwrap());
    }

    #[test]
    fn preserve_upstream_boundaries() {
        assert!(plan(19 * GIB, false, DEFAULT, None).is_err());
        for gib in [20, 24, 26] {
            let compact = plan(gib * GIB, false, DEFAULT, None).unwrap();
            assert_eq!(compact.elements, 272 << 20);
            assert!(!compact.drop_ldes);
            let full = plan(gib * GIB, true, DEFAULT, None).unwrap();
            assert_eq!(full.elements, DEFAULT);
            assert!(full.drop_ldes);
        }
        for gib in [27, 48] {
            for full in [false, true] {
                let large = plan(gib * GIB, full, DEFAULT, Some("default")).unwrap();
                assert_eq!(large.elements, DEFAULT);
                assert!(!large.drop_ldes && !large.recompute);
            }
        }
    }
}
