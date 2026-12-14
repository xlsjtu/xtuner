import os

import torch.distributed as dist

from examples.v1.ncp_d48_gr_ngram import data, prepare_data
from examples.v1.ncp_d48_gr_ngram.dependencies import activate


class OfflineOBFDConfig(data.InternTrainOBFDConfig):
    index_root: str = os.environ["INDEX_ROOT"]

    def build(self, tokenizer, dp_mesh, global_batch_size, micro_batch_size, seed, shuffle=True, total_step=None):
        from examples.v1.ncp_d48_gr_ngram import expanded_tensor, reader_local, s2

        reader_local.install()
        if self.context_length % 4:
            raise ValueError("Online D48 requires a 4-token-aligned context length")
        world = dist.get_world_size()
        if world != dp_mesh.size():
            raise ValueError("Online D48 requires SP=TP=EP=1")
        if global_batch_size != world * micro_batch_size:
            raise ValueError("Online D48 trainer local batch geometry differs")
        lanes = int(os.environ.get("D48_ONLINE_LANES", "8"))
        logical_dp = int(os.environ.get("D48_ONLINE_LOGICAL_DP", str(world // lanes)))
        if logical_dp * lanes != world or lanes < 1 or micro_batch_size < 1:
            raise ValueError("Invalid online D48 logical-DP/lane geometry")
        gas = micro_batch_size
        packs_per_batch = lanes * gas

        def factory(mesh):
            manifest = prepare_data.verify_manifest(
                self.manifest_path, tokenizer.name_or_path, self.index_root, require_ready=True
            )
            data.verify_pretrain_tokenizer(tokenizer, manifest, self.pad_token_id)
            base = data.build_loader(
                manifest,
                tokenizer,
                rank=mesh.get_local_rank(),
                world=logical_dp,
                packs_per_batch=packs_per_batch,
                index_root=self.index_root,
                context_length=self.context_length,
                buffer_tokens=max(65536, self.context_length * 8),
                buffer_documents=512,
                seed=seed,
            )
            return s2.S2Dataloader(
                base,
                mesh,
                window_batches=32,
                seed=seed,
                total_step=total_step,
                mode="reader_local",
                cost_metric="document_squared",
                reader_dp_width=lanes,
            )

        return expanded_tensor.ExpandedTensorDataloader(
            factory, sp=1, logical_dp=logical_dp, lanes=lanes, gas=gas, context_length=self.context_length
        )


activate()
