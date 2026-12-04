"""Numerical parity and lifecycle tests for SDPA, PagedAttention, and KV/prefix caches."""

import unittest

import torch

from tests import mps_available
from llm_inference_workshop.engine.attention.online import paged_attention
from llm_inference_workshop.engine.attention.sdpa import sdpa_attention
from llm_inference_workshop.engine.attention.standard import standard_attention
from llm_inference_workshop.engine.compression.kv import QuantizedKVCache, dequantize
from llm_inference_workshop.engine.kv_cache.contiguous import ContiguousKVCache
from llm_inference_workshop.engine.kv_cache.paged import PagePool, PagedKVCache
from llm_inference_workshop.engine.prefix.reuse import HashPrefixCache, RadixPrefixCache


def _supports_mps_bf16() -> bool:
    if not mps_available():
        return False
    from llm_inference_workshop.engine.decoding.greedy import mps_supports_bfloat16

    return mps_supports_bfloat16()


class SDPAParityTest(unittest.TestCase):
    def _rand_qkv(self, batch, q_heads, kv_heads, seq_len, head_dim, device, dtype, seed=0):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        q = torch.randn((batch, q_heads, seq_len, head_dim), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
        k = torch.randn((batch, kv_heads, seq_len, head_dim), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
        v = torch.randn((batch, kv_heads, seq_len, head_dim), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
        return q, k, v

    def _assert_sdpa_matches_standard(self, device, dtype, atol):
        scale = 64 ** -0.5

        # 1. Prefill (query_len == key_len) with GQA (16 Q / 8 KV heads)
        q, k, v = self._rand_qkv(2, 16, 8, 9, 64, device, dtype, seed=11)
        pos = torch.arange(9, device=device)
        std_cache = ContiguousKVCache()
        sdpa_cache = ContiguousKVCache()
        out_std = standard_attention(
            q, k, v, layer_idx=0, cache=std_cache, cache_position=pos,
            attention_mask=None, scale=scale, metadata=None,
        )
        out_sdpa = sdpa_attention(
            q, k, v, layer_idx=0, cache=sdpa_cache, cache_position=pos,
            attention_mask=None, scale=scale, metadata=None,
        )
        self.assertEqual(out_sdpa.shape, out_std.shape)
        self.assertEqual(out_sdpa.dtype, dtype)
        self.assertTrue(torch.allclose(out_sdpa.float(), out_std.float(), atol=atol, rtol=atol))

        # 2. Decode (query_len == 1)
        q_dec, k_dec, v_dec = self._rand_qkv(2, 16, 8, 1, 64, device, dtype, seed=12)
        pos_dec = torch.tensor([9], device=device)
        out_std_dec = standard_attention(
            q_dec, k_dec, v_dec, layer_idx=0, cache=std_cache, cache_position=pos_dec,
            attention_mask=None, scale=scale, metadata=None,
        )
        out_sdpa_dec = sdpa_attention(
            q_dec, k_dec, v_dec, layer_idx=0, cache=sdpa_cache, cache_position=pos_dec,
            attention_mask=None, scale=scale, metadata=None,
        )
        self.assertTrue(torch.allclose(out_sdpa_dec.float(), out_std_dec.float(), atol=atol, rtol=atol))

        # 3. Chunked / prefix prefill (1 < query_len < key_len)
        q_chk, k_chk, v_chk = self._rand_qkv(2, 16, 8, 4, 64, device, dtype, seed=13)
        pos_chk = torch.arange(10, 14, device=device)
        out_std_chk = standard_attention(
            q_chk, k_chk, v_chk, layer_idx=0, cache=std_cache, cache_position=pos_chk,
            attention_mask=None, scale=scale, metadata=None,
        )
        out_sdpa_chk = sdpa_attention(
            q_chk, k_chk, v_chk, layer_idx=0, cache=sdpa_cache, cache_position=pos_chk,
            attention_mask=None, scale=scale, metadata=None,
        )
        self.assertTrue(torch.allclose(out_sdpa_chk.float(), out_std_chk.float(), atol=atol, rtol=atol))

        # 4. Left-padded 2-D attention_mask including an all-masked row
        q_m, k_m, v_m = self._rand_qkv(3, 16, 8, 6, 64, device, dtype, seed=14)
        mask = torch.tensor(
            [
                [0, 0, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1],
                [0, 0, 0, 0, 0, 0],
            ],
            device=device,
            dtype=torch.bool,
        )
        pos_m = torch.arange(6, device=device)
        m_std_cache = ContiguousKVCache()
        m_sdpa_cache = ContiguousKVCache()
        out_std_m = standard_attention(
            q_m, k_m, v_m, layer_idx=0, cache=m_std_cache, cache_position=pos_m,
            attention_mask=mask, scale=scale, metadata=None,
        )
        out_sdpa_m = sdpa_attention(
            q_m, k_m, v_m, layer_idx=0, cache=m_sdpa_cache, cache_position=pos_m,
            attention_mask=mask, scale=scale, metadata=None,
        )
        self.assertFalse(torch.isnan(out_sdpa_m).any())
        self.assertTrue(torch.allclose(out_sdpa_m.float(), out_std_m.float(), atol=atol, rtol=atol))

        # Follow-up decode with extended mask
        q_m2, k_m2, v_m2 = self._rand_qkv(3, 16, 8, 1, 64, device, dtype, seed=15)
        mask2 = torch.cat((mask, torch.ones((3, 1), device=device, dtype=torch.bool)), dim=1)
        pos_m2 = torch.tensor([6], device=device)
        out_std_m2 = standard_attention(
            q_m2, k_m2, v_m2, layer_idx=0, cache=m_std_cache, cache_position=pos_m2,
            attention_mask=mask2, scale=scale, metadata=None,
        )
        out_sdpa_m2 = sdpa_attention(
            q_m2, k_m2, v_m2, layer_idx=0, cache=m_sdpa_cache, cache_position=pos_m2,
            attention_mask=mask2, scale=scale, metadata=None,
        )
        self.assertFalse(torch.isnan(out_sdpa_m2).any())
        self.assertTrue(torch.allclose(out_sdpa_m2.float(), out_std_m2.float(), atol=atol, rtol=atol))

    def test_sdpa_parity_cpu_fp32_and_bf16(self):
        self._assert_sdpa_matches_standard(torch.device("cpu"), torch.float32, atol=1e-4)
        self._assert_sdpa_matches_standard(torch.device("cpu"), torch.bfloat16, atol=2e-2)

    @unittest.skipUnless(mps_available(), "MPS is not available in this environment")
    def test_sdpa_parity_mps_fp32_fp16_bf16(self):
        dev = torch.device("mps")
        self._assert_sdpa_matches_standard(dev, torch.float32, atol=1e-4)
        self._assert_sdpa_matches_standard(dev, torch.float16, atol=2e-2)
        if _supports_mps_bf16():
            self._assert_sdpa_matches_standard(dev, torch.bfloat16, atol=2e-2)

    def test_sdpa_invalid_attention_mask_shape(self):
        q, k, v = self._rand_qkv(2, 4, 2, 4, 16, torch.device("cpu"), torch.float32)
        bad_mask = torch.ones((2, 3), dtype=torch.bool)
        with self.assertRaises(ValueError):
            sdpa_attention(
                q, k, v, layer_idx=0, cache=None, cache_position=torch.arange(4),
                attention_mask=bad_mask, scale=0.25, metadata=None,
            )


class ContiguousKVCacheTest(unittest.TestCase):
    def test_zero_length_update_and_growth(self):
        cache = ContiguousKVCache()
        self.assertEqual(cache.get_seq_length(0), 0)

        empty_k = torch.empty((1, 2, 0, 8))
        empty_v = torch.empty((1, 2, 0, 8))
        out_k, out_v = cache.update(empty_k, empty_v, layer_idx=0)
        self.assertEqual(out_k.size(-2), 0)
        self.assertEqual(out_v.size(-2), 0)
        self.assertEqual(cache.get_seq_length(0), 0)

        # Grow beyond default 64-token buffer across multiple steps
        refs_k, refs_v = [], []
        for step in range(80):
            k = torch.full((1, 2, 1, 8), float(step + 1))
            v = torch.full((1, 2, 1, 8), float(-(step + 1)))
            refs_k.append(k)
            refs_v.append(v)
            got_k, got_v = cache.update(k, v, layer_idx=0)
            self.assertEqual(got_k.shape, (1, 2, step + 1, 8))
            self.assertEqual(cache._layers[0][0].shape, (1, 2, step + 1, 8))

        # Zero-length update on populated cache must return existing stored layer
        z_k, z_v = cache.update(empty_k, empty_v, layer_idx=0)
        self.assertEqual(z_k.shape, (1, 2, 80, 8))
        self.assertTrue(torch.equal(z_k, torch.cat(refs_k, dim=-2)))
        self.assertTrue(torch.equal(z_v, torch.cat(refs_v, dim=-2)))

        cache.close()
        self.assertEqual(cache.get_seq_length(0), 0)
        self.assertEqual(cache._layers, {})

    def test_truncate_and_fork_cow_isolation(self):
        cache = ContiguousKVCache()
        k0 = torch.arange(1 * 2 * 6 * 4, dtype=torch.float32).reshape(1, 2, 6, 4)
        v0 = k0 + 100.0
        cache.update(k0, v0, layer_idx=0)
        cache.update(k0 * 2, v0 * 2, layer_idx=1)

        child = cache.fork(4)
        self.assertEqual(child.get_seq_length(0), 4)
        self.assertEqual(cache.get_seq_length(0), 6)

        # Mutating child must not overwrite parent
        child_new_k = torch.full((1, 2, 2, 4), 999.0)
        child_new_v = torch.full((1, 2, 2, 4), -999.0)
        child_k, child_v = child.update(child_new_k, child_new_v, layer_idx=0)
        self.assertEqual(child_k.shape, (1, 2, 6, 4))
        self.assertTrue(torch.equal(cache._layers[0][0], k0))
        self.assertTrue(torch.equal(cache._layers[0][1], v0))

        # Mutating parent after fork must not overwrite child
        parent_new_k = torch.full((1, 2, 1, 4), 777.0)
        parent_new_v = torch.full((1, 2, 1, 4), -777.0)
        cache.update(parent_new_k, parent_new_v, layer_idx=1)
        self.assertEqual(child.get_seq_length(1), 4)
        self.assertTrue(torch.equal(child._layers[1][0], (k0 * 2)[..., :4, :]))
        self.assertTrue(torch.equal(child_k[..., 4:, :], child_new_k))
        self.assertTrue(torch.equal(child_v[..., 4:, :], child_new_v))

        # Truncate to 2 and 0
        child.truncate(2)
        self.assertEqual(child.get_seq_length(0), 2)
        self.assertEqual(cache.get_seq_length(0), 6)
        child.truncate(0)
        self.assertEqual(child.get_seq_length(0), 0)
        with self.assertRaises(ValueError):
            child.truncate(1)
        with self.assertRaises(ValueError):
            cache.truncate(-1)
        with self.assertRaises(ValueError):
            cache.truncate(99)

    def test_external_layers_snapshot_restore_compatibility(self):
        cache = ContiguousKVCache()
        k_init = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4)
        v_init = k_init + 50.0
        cache.update(k_init, v_init, layer_idx=0)
        saved = cache._layers.copy()

        # First trial overwrites/advances cache
        step1_k = torch.full((1, 2, 1, 4), 111.0)
        step1_v = torch.full((1, 2, 1, 4), 222.0)
        out1_k, _ = cache.update(step1_k, step1_v, layer_idx=0)
        self.assertEqual(out1_k.shape[-2], 4)

        # Restore snapshot (as done in bench_nano_modules.py) and run second trial
        cache._layers = saved.copy()
        step2_k = torch.full((1, 2, 1, 4), 333.0)
        step2_v = torch.full((1, 2, 1, 4), 444.0)
        out2_k, out2_v = cache.update(step2_k, step2_v, layer_idx=0)
        self.assertTrue(torch.equal(out2_k[..., :3, :], k_init))
        self.assertTrue(torch.equal(out2_k[..., 3:, :], step2_k))
        self.assertTrue(torch.equal(out2_v[..., 3:, :], step2_v))


class PagedAndPrefixCacheTest(unittest.TestCase):
    def _run_paged_vs_standard(self, device, dtype, atol):
        gen = torch.Generator(device="cpu").manual_seed(77)
        batch, q_heads, kv_heads, head_dim = 2, 8, 4, 32
        scale = head_dim ** -0.5

        pool = PagePool(page_size=4, capacity=16)
        paged_cache = PagedKVCache(pool)
        std_cache = ContiguousKVCache()

        # Prefill 6 tokens (spans 2 pages with page_size=4)
        q = torch.randn((batch, q_heads, 6, head_dim), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
        k = torch.randn((batch, kv_heads, 6, head_dim), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
        v = torch.randn((batch, kv_heads, 6, head_dim), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
        mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], device=device, dtype=torch.bool)
        pos = torch.arange(6, device=device)

        out_std = standard_attention(
            q, k, v, layer_idx=0, cache=std_cache, cache_position=pos,
            attention_mask=mask, scale=scale, metadata=None,
        )
        out_paged = paged_attention(
            q, k, v, layer_idx=0, cache=paged_cache, cache_position=pos,
            attention_mask=mask, scale=scale, metadata=None,
        )
        self.assertTrue(torch.allclose(out_paged.float(), out_std.float(), atol=atol, rtol=atol))

        # Decode 4 more tokens crossing page boundary (6 -> 10)
        for step in range(6, 10):
            qd = torch.randn((batch, q_heads, 1, head_dim), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
            kd = torch.randn((batch, kv_heads, 1, head_dim), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
            vd = torch.randn((batch, kv_heads, 1, head_dim), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
            mask = torch.cat((mask, torch.ones((batch, 1), device=device, dtype=torch.bool)), dim=1)
            posd = torch.tensor([step], device=device)
            o_std = standard_attention(
                qd, kd, vd, layer_idx=0, cache=std_cache, cache_position=posd,
                attention_mask=mask, scale=scale, metadata=None,
            )
            o_pgd = paged_attention(
                qd, kd, vd, layer_idx=0, cache=paged_cache, cache_position=posd,
                attention_mask=mask, scale=scale, metadata=None,
            )
            self.assertTrue(torch.allclose(o_pgd.float(), o_std.float(), atol=atol, rtol=atol))

        paged_cache.close()
        self.assertEqual(pool.live[0], 0)

    def test_paged_attention_parity_cpu(self):
        self._run_paged_vs_standard(torch.device("cpu"), torch.float32, atol=1e-4)

    @unittest.skipUnless(mps_available(), "MPS is not available in this environment")
    def test_paged_attention_parity_mps(self):
        self._run_paged_vs_standard(torch.device("mps"), torch.float32, atol=1e-4)
        self._run_paged_vs_standard(torch.device("mps"), torch.float16, atol=2e-2)

    def test_hash_and_radix_prefix_caches_with_paged_kv(self):
        pool = PagePool(page_size=4, capacity=6)
        apc = HashPrefixCache(capacity=4, block_size=4)
        pool.evict = apc.evict

        cache = PagedKVCache(pool)
        prompt = tuple(range(10, 19))  # 9 tokens -> full blocks of 4 and 8, plus 9
        k = torch.randn((1, 2, 9, 8))
        v = torch.randn((1, 2, 9, 8))
        cache.append(k, v, layer_idx=0)
        apc.remember(prompt, cache)
        cache.close()

        # Shared prefix of 6 tokens hits block boundary 4 in HashPrefixCache
        query_tokens = (*prompt[:6], 99)
        self.assertEqual(apc.hit_length(query_tokens), 4)
        hit_len, forked = apc.lookup(query_tokens)
        self.assertEqual(hit_len, 4)
        self.assertEqual(forked.get_seq_length(0), 4)
        forked.close()
        apc.close()
        self.assertEqual(pool.live[0], 0)

        # RadixPrefixCache matches non-block-aligned prefix (6 tokens)
        radix = RadixPrefixCache(capacity=4)
        c1 = ContiguousKVCache()
        c1.update(k, v, layer_idx=0)
        radix.remember(prompt, c1)
        self.assertEqual(radix.hit_length(query_tokens), 6)
        r_len, r_fork = radix.lookup(query_tokens)
        self.assertEqual(r_len, 6)
        self.assertEqual(r_fork.get_seq_length(0), 6)
        radix.close()

    def test_paged_kv_int8_roundtrip(self):
        pool = PagePool(page_size=4, capacity=8, int8=True)
        cache = PagedKVCache(pool)
        k = torch.randn((1, 2, 6, 16))
        v = torch.randn((1, 2, 6, 16))
        out_k, out_v = cache.update(k, v, layer_idx=0)
        self.assertEqual(out_k.shape, k.shape)
        self.assertTrue(torch.allclose(out_k, k, atol=0.1))
        self.assertTrue(torch.allclose(out_v, v, atol=0.1))
        cache.close()
        self.assertEqual(pool.live[0], 0)

    def test_keep_indices_physical_buffer_shrinking_and_post_shrink_growth(self):
        torch.manual_seed(11)
        for cache_cls in (ContiguousKVCache, QuantizedKVCache):
            with self.subTest(cache=cache_cls.__name__):
                # 512 -> 16 and 512 -> 1 shrink to <= 64; 512 -> 128 shrinks to 128; 512 -> 511 stays 512
                for keep_len, max_expected_cap in ((16, 64), (1, 64), (128, 128), (511, 512)):
                    cache = cache_cls()
                    k = torch.randn((1, 4, 512, 16), dtype=torch.bfloat16)
                    v = torch.randn((1, 4, 512, 16), dtype=torch.bfloat16)
                    cache.update(k, v, 0)
                    self.assertGreaterEqual(cache._buffers[0][0].size(-2), 512)
                    kept = list(range(keep_len))
                    dropped = cache.keep_indices(0, kept)
                    self.assertEqual(dropped, 512 - keep_len)
                    self.assertEqual(cache.get_seq_length(0), keep_len)
                    cap = cache._buffers[0][0].size(-2)
                    if keep_len == 511:
                        self.assertEqual(cap, 512)
                    else:
                        self.assertLessEqual(cap, max_expected_cap)
                    cache.close()

                # 32 -> 0 releases layers and buffers
                c_empty = cache_cls()
                c_empty.update(torch.randn((1, 2, 32, 8)), torch.randn((1, 2, 32, 8)), 0)
                self.assertEqual(c_empty.keep_indices(0, []), 32)
                self.assertNotIn(0, c_empty._layers)
                self.assertNotIn(0, c_empty._buffers)
                c_empty.close()

                # 256 -> 132 shrinks to 192 and handles 32-step decode growth without reallocating
                c_grow = cache_cls()
                kg = torch.randn((1, 2, 256, 8), dtype=torch.bfloat16)
                vg = torch.randn((1, 2, 256, 8), dtype=torch.bfloat16)
                c_grow.update(kg, vg, 0)
                self.assertEqual(c_grow.keep_indices(0, [*range(4), *range(128, 256)]), 124)
                self.assertEqual(c_grow._buffers[0][0].size(-2), 192)
                buf_ptr = c_grow._buffers[0][0].untyped_storage().data_ptr()
                for step in range(32):
                    dk = torch.randn((1, 2, 1, 8), dtype=torch.bfloat16)
                    dv = torch.randn((1, 2, 1, 8), dtype=torch.bfloat16)
                    c_grow.update(dk, dv, 0)
                    self.assertEqual(c_grow.get_seq_length(0), 132 + step + 1)
                self.assertEqual(c_grow._buffers[0][0].untyped_storage().data_ptr(), buf_ptr)
                c_grow.close()

    def test_keep_sink_window_overlap_cow_and_paged_int8_no_double_quant(self):
        torch.manual_seed(55)
        k = torch.randn((1, 2, 256, 16), dtype=torch.bfloat16)
        v = torch.randn((1, 2, 256, 16), dtype=torch.bfloat16)
        expected_k = torch.cat((k[..., :4, :], k[..., 128:, :]), dim=-2)

        # Contiguous & Quantized overlap case (256 -> 132, [4:132] overlaps [128:256]) + CoW fork
        for cache_cls in (ContiguousKVCache, QuantizedKVCache):
            c = cache_cls()
            c.update(k.clone(), v.clone(), 0)
            forked = c.fork(256)
            dropped = forked.keep_sink_window(0, 4, 128)
            self.assertEqual(dropped, 124)
            self.assertEqual(forked.get_seq_length(0), 132)
            self.assertEqual(c.get_seq_length(0), 256)
            self.assertEqual(forked._buffers[0][0].size(-2), 192)
            if cache_cls is ContiguousKVCache:
                self.assertTrue(torch.equal(forked.get_keys(0), expected_k))
            else:
                self.assertTrue(torch.allclose(forked.get_keys(0, dtype=torch.float32), expected_k.float(), atol=0.1))
            # Unshared in-place overlap case
            c_unshared = cache_cls()
            c_unshared.update(k.clone(), v.clone(), 0)
            c_unshared.keep_sink_window(0, 4, 128)
            if cache_cls is ContiguousKVCache:
                self.assertTrue(torch.equal(c_unshared.get_keys(0), expected_k))
            else:
                self.assertTrue(torch.equal(c_unshared.get_keys(0, dtype=torch.float32), forked.get_keys(0, dtype=torch.float32)))
            c_unshared.close()
            forked.close()
            c.close()

        # PagedKVCache(int8=True) keep_indices & keep_sink_window preserve exact raw quantized tensors
        pool = PagePool(page_size=16, capacity=64, int8=True)
        p_full = PagedKVCache(pool)
        p_full.update(k.clone(), v.clone(), 0)
        orig_k_data, orig_k_scale = p_full._gather_raw_parts(0, keys_only=True)
        expected_raw_kd = torch.cat((orig_k_data[..., :4, :], orig_k_data[..., 128:, :]), dim=-2)
        expected_raw_ks = torch.cat((orig_k_scale[..., :4, :], orig_k_scale[..., 128:, :]), dim=-2)

        p_fork_idx = p_full.fork(256)
        p_fork_sw = p_full.fork(256)
        self.assertEqual(p_fork_idx.keep_indices(0, [*range(4), *range(128, 256)]), 124)
        self.assertEqual(p_fork_sw.keep_sink_window(0, 4, 128), 124)
        self.assertEqual(p_full.get_seq_length(0), 256)
        for compressed in (p_fork_idx, p_fork_sw):
            kd, ks = compressed._gather_raw_parts(0, keys_only=True)
            self.assertTrue(torch.equal(kd, expected_raw_kd))
            self.assertTrue(torch.equal(ks, expected_raw_ks))
            self.assertTrue(torch.equal(
                compressed.get_keys(0),
                dequantize(expected_raw_kd, expected_raw_ks, torch.bfloat16),
            ))
        p_fork_idx.close()
        p_fork_sw.close()
        p_full.close()
        self.assertEqual(pool.live[0], 0)

    def test_fork_shorter_than_stored_preserves_eviction_positions_and_zero_eviction_invariant(self):
        torch.manual_seed(71)
        pools = []

        def make_paged(int8: bool):
            pool = PagePool(page_size=3, capacity=32, int8=int8)
            pools.append(pool)
            return PagedKVCache(pool)

        factories = (
            ("ContiguousKVCache", ContiguousKVCache),
            ("QuantizedKVCache", QuantizedKVCache),
            ("PagedKVCache(fp)", lambda: make_paged(False)),
            ("PagedKVCache(int8)", lambda: make_paged(True)),
        )
        for name, make_cache in factories:
            with self.subTest(cache=name):
                # Zero-eviction invariant across fork(length < stored) and fork(0)
                c_clean = make_cache()
                c_clean.update(torch.randn((1, 2, 8, 8)), torch.randn((1, 2, 8, 8)), 0)
                f_clean = c_clean.fork(5)
                self.assertEqual(f_clean._positions, {})
                self.assertEqual(f_clean._evicted, {})
                self.assertIsNone(f_clean.get_prefix_positions(0))
                self.assertEqual(f_clean.get_logical_length(0), 5)
                f_zero = c_clean.fork(0)
                self.assertEqual(f_zero._positions, {})
                self.assertEqual(f_zero._evicted, {})
                self.assertIsNone(f_zero.get_prefix_positions(0))
                f_clean.close()
                f_zero.close()
                c_clean.close()

                # Post-eviction multi-step sequence: [0..9] -> sink(2,4)=[0,1,6,7,8,9] -> +2=[..,10,11]
                # -> keep_indices([0,2,4,6,7])=[0,6,8,10,11] -> +2=[0,6,8,10,11,12,13] (stored=7, logical=14)
                cache = make_cache()
                cache.update(torch.randn((1, 2, 10, 8)), torch.randn((1, 2, 10, 8)), 0)
                cache.keep_sink_window(0, 2, 4)
                cache.update(torch.randn((1, 2, 2, 8)), torch.randn((1, 2, 2, 8)), 0)
                cache.keep_indices(0, [0, 2, 4, 6, 7])
                cache.update(torch.randn((1, 2, 2, 8)), torch.randn((1, 2, 2, 8)), 0)
                self.assertEqual(cache.get_prefix_positions(0), [0, 6, 8, 10, 11, 12, 13])
                self.assertEqual(cache.get_logical_length(0), 14)

                # fork(7 == stored)
                f_full = cache.fork(7)
                self.assertEqual(f_full.get_prefix_positions(0), [0, 6, 8, 10, 11, 12, 13])
                self.assertEqual(f_full.get_logical_length(0), 14)

                # fork(5 < stored) preserves sliced positions & evicted=7 (logical=12)
                f_five = cache.fork(5)
                self.assertEqual(f_five.get_prefix_positions(0), [0, 6, 8, 10, 11])
                self.assertEqual(f_five.get_logical_length(0), 12)
                f_five.update(torch.randn((1, 2, 1, 8)), torch.randn((1, 2, 1, 8)), 0)
                self.assertEqual(f_five.get_prefix_positions(0), [0, 6, 8, 10, 11, 12])
                self.assertEqual(f_five.get_logical_length(0), 13)

                # fork(2 < stored) across eviction gap: [0, 6] -> logical=7, evicted=5
                f_two = cache.fork(2)
                self.assertEqual(f_two.get_prefix_positions(0), [0, 6])
                self.assertEqual(f_two.get_logical_length(0), 7)
                f_two.update(torch.randn((1, 2, 1, 8)), torch.randn((1, 2, 1, 8)), 0)
                self.assertEqual(f_two.get_prefix_positions(0), [0, 6, 7])
                self.assertEqual(f_two.get_logical_length(0), 8)

                # fork(0) clears metadata
                f_empty = cache.fork(0)
                self.assertEqual(f_empty._positions, {})
                self.assertEqual(f_empty._evicted, {})
                self.assertIsNone(f_empty.get_prefix_positions(0))
                self.assertEqual(f_empty.get_logical_length(0), 0)

                f_full.close()
                f_five.close()
                f_two.close()
                f_empty.close()
                cache.close()

        for pool in pools:
            self.assertEqual(pool.live.get(0, 0), 0)


if __name__ == "__main__":
    unittest.main()
