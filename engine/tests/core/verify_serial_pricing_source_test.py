#!/usr/bin/env python3
"""Source-contract screens for the CUDA serial verifier's count-only path.

These do not execute CUDA or establish the total runtime admission price.
"""
from pathlib import Path
import unittest

ENGINE = Path(__file__).resolve().parents[2]
VERIFY = (ENGINE / "src/core/verify.cpp").read_text()
GENERATE = (ENGINE / "src/program/generate.cpp").read_text()


class VerifySerialPricing(unittest.TestCase):
    def test_cuda_provider_is_not_rejected_and_probe_is_isolated(self):
        price = VERIFY.split("bool Verifier::price_serial_init(", 1)[1].split("bool Verifier::init_impl(", 1)[0]
        backend_guard = price.split("#if", 1)[1].split("\n", 1)[0]
        self.assertNotIn("STRATA_MOE_PROVIDER", backend_guard)
        for flag in ("STRATA_GPU_METAL", "STRATA_USE_HIP", "STRATA_HIP_GFX906"):
            self.assertIn(flag, backend_guard)
        self.assertIn("Verifier probe;", price)
        self.assertIn("probe.init_impl(wt, g, ss, hits, head, max_t, err, &counted)", price)
        for guard in ("!tap_req_.empty()", 'std::getenv("STRATA_TAP_FILE")', "g_trace", "g_megakernel()", "bal_"):
            self.assertIn(guard, price)

    def test_count_path_guards_staging_warmup_and_arena_allocation(self):
        init = VERIFY.split("bool Verifier::init_impl(", 1)[1]
        before_arena = init.split("if (cudaMalloc(&arena_, count.used)", 1)[0]
        self.assertIn("if (!bytes_only) return mapped(size, h, d);", before_arena)
        self.assertIn("if (!bytes_only && q4s_any && !strata::kernels::q4s_init(device_))", before_arena)
        self.assertIn("if (bytes_only) {\n        constexpr uint64_t granule = 2ull << 20;", before_arena)
        self.assertLess(before_arena.index("if (bytes_only) {\n        constexpr uint64_t granule"),
                        before_arena.rindex("return true;"))
        # The only provider lookup in init is in the non-counting setup block.
        self.assertEqual(before_arena.count("provider_ = providers_ ? providers_->at(device_) : nullptr;"), 1)
        self.assertLess(before_arena.index("if (!bytes_only) {"), before_arena.index("provider_ = providers_"))

    def test_both_shared_owner_arrays_bind_before_pricing(self):
        for size in ("4", "2"):
            pattern = (r"std::array<Verifier,\s*" + size + r"> vf;\s*"
                       r"#if defined\(STRATA_MOE_PROVIDER\) && STRATA_MOE_PROVIDER\s*"
                       r"for \(auto& verifier : vf\) verifier\.bind_providers\(cuda_providers\);\s*#endif")
            self.assertRegex(GENERATE, pattern)


if __name__ == "__main__":
    unittest.main()
