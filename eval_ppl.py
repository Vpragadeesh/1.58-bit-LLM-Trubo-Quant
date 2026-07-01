"""Evaluate perplexity of BitNet model with TurboQuant KV cache."""
import torch, gc, json, argparse
from datasets import load_dataset
from turboquant import create_turboquant_model


@torch.no_grad()
def compute_ppl(model, tokenizer, texts, max_length=512, stride=256):
    model.eval()
    nlls = []
    for text in texts:
        tokens = tokenizer.encode(text, return_tensors='pt', truncation=True, max_length=max_length)
        if tokens.shape[1] < 10:
            continue
        seq_len = tokens.shape[1]
        nll = 0.0
        n_tokens = 0
        prev_end = 0
        for begin in range(0, seq_len, stride):
            end = min(begin + max_length, seq_len)
            input_ids = tokens[:, begin:end]
            target_len = end - begin
            logits = model(input_ids, use_cache=False).logits
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            loss = torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction='sum'
            )
            nll += loss.item()
            n_tokens += target_len - 1
        nlls.append(nll / max(n_tokens, 1))
    return torch.tensor(nlls).exp().mean().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bit_width', type=int, default=3, help='TurboQuant bit width (2-8)')
    parser.add_argument('--max_samples', type=int, default=10, help='Number of test samples')
    parser.add_argument('--max_length', type=int, default=256, help='Max sequence length')
    args = parser.parse_args()

    print(f'Loading model with TurboQuant ({args.bit_width} bits)...')
    model, tokenizer, _ = create_turboquant_model(bit_width=args.bit_width)

    print('Loading WikiText-2 test dataset...')
    ds = load_dataset('EleutherAI/wikitext_document_level', 'wikitext-2-raw-v1', split='test')
    texts = [ex['page'] for ex in ds if len(ex['page'].split()) > 20][:args.max_samples]

    ppl = compute_ppl(model, tokenizer, texts, max_length=args.max_length)
    print(f'PPL @ {args.bit_width} bits: {ppl:.2f}')

    del model
    gc.collect()
    return ppl


if __name__ == '__main__':
    main()
