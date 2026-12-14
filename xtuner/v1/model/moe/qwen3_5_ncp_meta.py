"""NCP with partial MetaMoE in the concept predictor.

Reference ownership and interleaving: metamoe-ncp-merge at 803b3c6d.
By default each predictor layer keeps 192 local experts (Top-4); four root-owned
384-expert pools (Top-4) are reused by six layers each. This preserves
the original routed FFN parameter budget and eight active routed experts.
Root ownership is intentional: shared weights must not be independently
registered or sharded by each caller's layer FSDP unit.
"""

from typing import Literal

from pydantic import Field, computed_field, model_validator
from torch import nn

from xtuner.v1.loss.expert_load import PartialMetaLoadContext, expert_load_statistics
from xtuner.v1.model.moe.moe import MoE
from xtuner.v1.model.moe.qwen3_5_ncp import Qwen3_5_NCPMoE, Qwen3_5_NCPMoEConfig
from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEDecoderLayer, MoEGate
from xtuner.v1.module.decoder_layer.partial_meta_decoder import MetaExpertPool, PartialMetaDecoderLayer
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig


class Qwen3_5_NCPMetaMoE(Qwen3_5_NCPMoE):
    """Native NCP execution with explicitly passed, singly owned Meta pools."""

    def __init__(self, config):
        super().__init__(config)
        self.aux_loss = PartialMetaLoadContext(
            (config.concept_encoder_layers, config.concept_predictor_layers, config.concept_decoder_layers),
            config.n_routed_experts,
            config.meta_local_experts,
            config.meta_num_pools,
            config.meta_pool_size,
            config.meta_topk,
        )

    def build_layers(self, config):
        """Reuse native layer construction; allocate each root pool at its
        first caller."""
        self.meta_pools = nn.ModuleList()

        def make_layer(**kwargs):
            kwargs["gr_cfg"] = config.gr_config
            index = kwargs["layer_idx"] - config.concept_encoder_layers
            if not 0 <= index < config.concept_predictor_layers:
                return MoEDecoderLayer(**kwargs)
            router = config.router.model_copy(
                update={"router_scaling_factor": config.router.router_scaling_factor / 2}
            )
            kwargs.update(
                n_routed_experts=config.meta_local_experts, num_experts_per_tok=config.meta_topk, router_config=router
            )
            layer = PartialMetaDecoderLayer(**kwargs)
            if index < config.meta_num_pools:
                gate = MoEGate(
                    hidden_size=config.hidden_size,
                    n_routed_experts=config.meta_pool_size,
                    num_experts_per_tok=config.meta_topk,
                    router_config=router,
                    gate_bias=config.gate_bias,
                    router_compute_dtype=config.router_compute_dtype,
                )
                experts = layer.build_experts(
                    hidden_size=config.hidden_size,
                    moe_intermediate_size=config.moe_intermediate_size,
                    n_routed_experts=config.meta_pool_size,
                    moe_bias=config.moe_bias,
                    ep_mesh=self.ep_mesh,
                    expert_tp_mesh=self.expert_tp_mesh,
                    ep_tp_mesh=self.ep_tp_mesh,
                    float8_cfg=config.float8_cfg,
                    moe_act_fn_cfg=config.moe_act_fn_cfg,
                    expert_backend=config.expert_backend,
                    sonicmoe_cfg=config.sonicmoe_cfg,
                )
                self.meta_pools.append(MetaExpertPool(gate, experts))
            return layer

        self.moe_decoder_layer_cls = make_layer
        return MoE.build_layers(self, config)

    def ncp_layer_kwargs(self, index):
        """Pass a pool as a runtime input; do not alias its parameters into
        layer registries."""
        index -= self.config.concept_encoder_layers
        if 0 <= index < self.config.concept_predictor_layers:
            return {"meta_pool": self.meta_pools[index % self.config.meta_num_pools]}
        return {}

    def expert_load_statistics(self, counts):
        """Exclude padding and name shared-pool observations explicitly."""
        return expert_load_statistics(counts, self.aux_loss.sizes, self.aux_loss.labels)


class Qwen3_5_NCPMetaMoEConfig(Qwen3_5_NCPMoEConfig):
    """Configure local and cross-layer expert banks by their shared budget."""

    model_type: str = "qwen3_5_ncp_meta_moe"
    router: NoAuxRouterConfig = NoAuxRouterConfig(
        scoring_func="sigmoid",
        router_scaling_factor=1.0,
        norm_topk_prob=True,
        n_group=1,
        topk_group=1,
        bias_update_method="quantile",
    )
    expert_backend: Literal["grouped_gemm", "sonicmoe"] = "sonicmoe"
    with_shared_expert_gate: bool = False
    meta_local_expert_ratio: float = Field(default=0.75, gt=0, lt=1)
    meta_num_pools: int = Field(default=4, gt=0)
    meta_topk: int = 4

    @model_validator(mode="before")
    @classmethod
    def restore_resolved_layout(cls, values):
        """Accept older saved configs and our serialized, derived local
        count."""
        if isinstance(values, dict) and "meta_local_experts" in values:
            values = values.copy()
            local = values.pop("meta_local_experts")
            total = values.get("n_routed_experts", cls.model_fields["n_routed_experts"].default)
            if total <= 0:
                raise ValueError("n_routed_experts must be positive")
            ratio = values.setdefault("meta_local_expert_ratio", local / total)
            if ratio * total != local:
                raise ValueError("meta_local_experts conflicts with meta_local_expert_ratio")
        return values

    @computed_field
    def meta_local_experts(self) -> int:
        return int(self.n_routed_experts * self.meta_local_expert_ratio)

    @property
    def meta_pool_size(self) -> int:
        return self.concept_predictor_layers * (self.n_routed_experts - self.meta_local_experts) // self.meta_num_pools

    @model_validator(mode="after")
    def validate_meta(self):
        if self.meta_topk < 1 or self.num_experts_per_tok != 2 * self.meta_topk:
            raise ValueError("Partial MetaMoE splits num_experts_per_tok equally between local and shared banks")
        if not (self.n_routed_experts * self.meta_local_expert_ratio).is_integer():
            raise ValueError("meta_local_expert_ratio must yield a whole number of local experts")
        if self.concept_predictor_layers % self.meta_num_pools:
            raise ValueError("meta_num_pools must divide the predictor layer count for equal interleaving")
        if min(self.meta_local_experts, self.meta_pool_size) <= self.meta_topk:
            raise ValueError("each expert bank must support the QB Top-(k+1) cutoff")
        if not isinstance(self.router, NoAuxRouterConfig) or self.router.bias_update_method != "quantile":
            raise ValueError("Partial MetaMoE requires quantile-balanced routing")
        if self.expert_backend != "sonicmoe" or self.float8_cfg is not None or self.freeze_routers:
            raise ValueError("Partial MetaMoE requires BF16 SonicMoE with trainable routers")
        if self.n_shared_experts != 1 or self.with_shared_expert_gate:
            raise ValueError("Partial MetaMoE retains one ungated shared expert per layer")
        return self

    def build(self) -> Qwen3_5_NCPMetaMoE:
        """Build partial MetaMoE with the inherited root/layer FSDP and global-
        step QB lifecycle."""
        return Qwen3_5_NCPMetaMoE(self)
