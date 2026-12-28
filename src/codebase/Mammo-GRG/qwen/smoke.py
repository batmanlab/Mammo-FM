"""Check the Mammo-GRG stages on CPU using a tiny random decoder and synthetic feature maps."""

import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from data import embedding_paths
from infer import generate
from model import MammoQwen
from refine import ZS_KEYS, build_messages


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    views = ["LMLO", "LCC", "RMLO", "RCC"]
    paths = {v: v + ".pt" for v in reversed(views)}
    assert [p.stem for p in embedding_paths({"embeddings": paths}, ".")] == views
    evidence = [
        {"image_laterality": v[0], "image_view_type": v[1:], **{k: 0 for k in ZS_KEYS.values()}}
        for v in views
    ]
    assert build_messages("Test report", evidence)
    try:
        build_messages("Test report", evidence[:-1])
    except ValueError:
        pass
    else:
        raise AssertionError("Incomplete exams must be rejected")
    cfg = Qwen3_5TextConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        vocab_size=64,
        pad_token_id=0,
        tie_word_embeddings=False,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [2, 2, 2],
            "partial_rotary_factor": 1.0,
        },
    )
    lm = Qwen3_5ForCausalLM(cfg)
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    ids = torch.tensor(
        [[2, -200, 3, -200, 4, -200, 5, -200, 6, 7, 8], [1, 2, -200, 3, -200, 4, -200, 5, -200, 6, 0]]
    )
    labels = ids.masked_fill(ids < 6, -100)
    batch = dict(
        input_ids=ids, attention_mask=ids.ne(0), labels=labels, images=torch.randn(2, 4, 1, 2048, 48, 29)
    )
    weights = None
    for stage in (1, 2):
        m = MammoQwen(lm, None if stage == 1 else list(range(9)), queries=4)
        if stage == 2:
            m.mm_projector.load_state_dict(weights)
        m.train()
        x, mask, y = m.fuse(**batch)
        assert x.size() == (2, 23, 64) and mask.sum() == 45 and (y != -100).sum() == 4
        assert torch.equal(y[0, -3:], ids[0, -3:]) and y[1, -2] == 6
        loss, n = m(**batch)
        (loss / n).backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in m.parameters()
            if p.requires_grad
        )
        assert m.mm_projector.view_positional_embeddings.grad.abs().sum() > 0
        if stage == 2:
            assert m.token_rows.grad.abs().sum() > 0 and any(
                "b.weight" in k and p.grad.abs().sum() > 0 for k, p in m.named_parameters()
            )
        torch.optim.AdamW((p for p in m.parameters() if p.requires_grad), lr=1e-4).step()
        m.restore(m.trainable_state())
        weights = m.mm_projector.state_dict()
        print("CPU pass", stage, float(loss.detach() / n))

    m.eval()
    seq = generate(m, ids[:1, :9], batch["images"][:1], 63, 0, limit=2)
    assert seq.shape[0] == 1 and 1 <= seq.shape[1] <= 2
    print("CPU generation passed")


if __name__ == "__main__":
    main()
