from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .interface import (
    bf16_m_grouped_gemm_nt_masked,
    bf16_gemm_nn,
    bf16_gemm_nt,
    bf16_gemm_tn,
    bf16_gemm_tt,
    cublaslt_gemm_nn,
    cublaslt_gemm_nt,
    cublaslt_gemm_tn,
    cublaslt_gemm_tt,
    einsum,
    # legacy aliases
    fp8_einsum,
    fp8_fp4_gemm_nn,
    fp8_fp4_gemm_nt,
    fp8_fp4_gemm_tn,
    fp8_fp4_gemm_tt,
    fp8_gemm_nn,
    fp8_m_grouped_gemm_nt_masked,
    fp8_gemm_nt,
    fp8_gemm_tn,
    fp8_gemm_tt,
    fp8_gemm_nt_skip_head_mid,
    fp8_mqa_logits,
    fp8_paged_mqa_logits,
    get_paged_mqa_logits_metadata,
    k_grouped_fp8_gemm_nt_contiguous,
    k_grouped_fp8_gemm_tn_contiguous,
    m_grouped_bf16_gemm_nt_contiguous,
    m_grouped_bf16_gemm_nt_masked,
    m_grouped_fp8_fp4_gemm_nt_contiguous,
    m_grouped_fp8_fp4_gemm_nt_masked,
    m_grouped_fp8_gemm_nn_contiguous,
    m_grouped_fp8_gemm_nt_contiguous,
    m_grouped_fp8_gemm_nt_contiguous_swiglu,
    m_grouped_fp8_gemm_nt_masked,
    k_grouped_bf16_gemm_tn_contiguous,
    tf32_hc_prenorm_gemm,
)
from . import testing as testing
from . import utils as utils
from .utils import (
    get_col_major_tma_aligned_tensor as get_col_major_tma_aligned_tensor,
)
from .utils import (
    get_k_grouped_mn_major_tma_aligned_packed_ue8m0_tensor as get_k_grouped_mn_major_tma_aligned_packed_ue8m0_tensor,
)
from .utils import (
    get_mk_alignment_for_contiguous_layout as get_mk_alignment_for_contiguous_layout,
)
from .utils import (
    get_mn_major_tma_aligned_packed_ue8m0_tensor as get_mn_major_tma_aligned_packed_ue8m0_tensor,
)
from .utils import get_mn_major_tma_aligned_tensor as get_mn_major_tma_aligned_tensor
from .utils import get_num_sms as get_num_sms
from .utils import get_tc_util as get_tc_util
from .utils import get_tma_aligned_size as get_tma_aligned_size
from .utils import set_num_sms as set_num_sms
from .utils import set_tc_util as set_tc_util
from .utils import (
    transform_sf_into_required_layout as transform_sf_into_required_layout,
)

# Optional re-export so older installed MATE builds remain importable.
_MEGA_MOE_NAMES = (
    "SymmBuffer",
    "MegaMoESymmBuffer",
    "MegaMoEPrefillSymmBuffer",
    "PrefillSymmBuffer",
    "bf16_mega_gate",
    "check_mega_gate_support",
    "get_bf16_mega_gate_config",
    "get_mega_gate_capabilities",
    "is_mega_gate_available",
    "mega_mhc",
    "mhc_fused_post_pre",
    "check_mega_mhc_support",
    "get_mega_mhc_capabilities",
    "is_mega_mhc_available",
    "fp8_fp4_mega_moe",
    "fp8_fp8_mega_moe",
    "check_mega_moe_support",
    "get_block_m_for_mega_moe",
    "get_mega_moe_capabilities",
    "get_symm_buffer_for_mega_moe",
    "get_token_alignment_for_mega_moe",
    "is_mega_moe_available",
    "transform_weights_for_mega_moe",
)
try:
    from mate.mega_gate import (
        bf16_mega_gate as bf16_mega_gate,
        check_mega_gate_support as check_mega_gate_support,
        get_bf16_mega_gate_config as get_bf16_mega_gate_config,
        get_mega_gate_capabilities as get_mega_gate_capabilities,
        is_mega_gate_available as is_mega_gate_available,
    )
    from mate.mega_mhc import (
        check_mega_mhc_support as check_mega_mhc_support,
        get_mega_mhc_capabilities as get_mega_mhc_capabilities,
        is_mega_mhc_available as is_mega_mhc_available,
        mega_mhc as mega_mhc,
        mhc_fused_post_pre as mhc_fused_post_pre,
    )
    from mate.mega_moe import (
        MegaMoEPrefillSymmBuffer as MegaMoEPrefillSymmBuffer,
        MegaMoESymmBuffer as MegaMoESymmBuffer,
        PrefillSymmBuffer as PrefillSymmBuffer,
        SymmBuffer as SymmBuffer,
        check_mega_moe_support as check_mega_moe_support,
        fp8_fp4_mega_moe as fp8_fp4_mega_moe,
        fp8_fp8_mega_moe as fp8_fp8_mega_moe,
        get_block_m_for_mega_moe as get_block_m_for_mega_moe,
        get_mega_moe_capabilities as get_mega_moe_capabilities,
        get_symm_buffer_for_mega_moe as get_symm_buffer_for_mega_moe,
        get_token_alignment_for_mega_moe as get_token_alignment_for_mega_moe,
        is_mega_moe_available as is_mega_moe_available,
        transform_weights_for_mega_moe as transform_weights_for_mega_moe,
    )
except ImportError:  # pragma: no cover - MATE without the Mega MoE family
    pass

_MEGA_MOE_EXPORTS = [name for name in _MEGA_MOE_NAMES if name in globals()]

try:
    from ._build_meta import __git_version__ as __git_version__
except Exception:
    __git_version__ = "unknown"


def _load_version() -> str:
    try:
        return version("deep-gemm")
    except PackageNotFoundError:
        pass

    try:
        from ._build_meta import __version__ as build_version

        return build_version
    except Exception:
        pass

    try:
        return (
            (Path(__file__).resolve().parents[3] / "version.txt")
            .read_text(encoding="utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


__version__ = _load_version()
# utilities
# "get_num_sms",
# "set_num_sms",
# "get_tc_util",
# "set_tc_util",
# "get_mk_alignment_for_contiguous_layout",
# "get_col_major_tma_aligned_tensor",
# "get_mn_major_tma_aligned_tensor",

__all__ = [
    "__git_version__",
    "__version__",
    "testing",
    "utils",
    "get_tma_aligned_size",
    "get_mn_major_tma_aligned_packed_ue8m0_tensor",
    "get_k_grouped_mn_major_tma_aligned_packed_ue8m0_tensor",
    "transform_sf_into_required_layout",
    # GEMM
    "bf16_gemm_nt",
    "bf16_gemm_nn",
    "bf16_gemm_tn",
    "bf16_gemm_tt",
    "cublaslt_gemm_nt",
    "cublaslt_gemm_nn",
    "cublaslt_gemm_tn",
    "cublaslt_gemm_tt",
    "einsum",
    "m_grouped_bf16_gemm_nt_contiguous",
    "m_grouped_bf16_gemm_nt_masked",
    "m_grouped_fp8_fp4_gemm_nt_contiguous",
    "m_grouped_fp8_fp4_gemm_nt_masked",
    "m_grouped_fp8_gemm_nn_contiguous",
    "m_grouped_fp8_gemm_nt_contiguous",
    "m_grouped_fp8_gemm_nt_contiguous_swiglu",
    "m_grouped_fp8_gemm_nt_masked",
    "k_grouped_bf16_gemm_tn_contiguous",
    "k_grouped_fp8_gemm_nt_contiguous",
    "k_grouped_fp8_gemm_tn_contiguous",
    "fp8_fp4_gemm_nt",
    "fp8_gemm_nt",
    "fp8_gemm_nn",
    "fp8_gemm_tn",
    "fp8_gemm_tt",
    "fp8_gemm_nt_skip_head_mid",
    "fp8_fp4_gemm_nn",
    "fp8_fp4_gemm_tn",
    "fp8_fp4_gemm_tt",
    "fp8_einsum",
    "tf32_hc_prenorm_gemm",
    # MQA
    "get_paged_mqa_logits_metadata",
    "fp8_paged_mqa_logits",
    "fp8_mqa_logits",
    # MegaMoE
    *_MEGA_MOE_EXPORTS,
    # legacy aliases
    "fp8_m_grouped_gemm_nt_masked",
    "bf16_m_grouped_gemm_nt_masked",
]
