from maestro_etude.naming import check_id


def test_valid_ids():
    for i in (
        "rms_norm_bf16",
        "sparse_mqa_decode_dsv41flash_fp8",
        "fused_moe_w4a16_mxfp4",
        "gemm_fp8_block128",  # the block size is part of the precision suffix
    ):
        assert check_id(i) == [], i


def test_invalid_ids():
    assert check_id("RmsNorm_bf16")
    assert check_id("rms_norm")  # no precision suffix
    assert check_id("fp8_rms_norm_x")
