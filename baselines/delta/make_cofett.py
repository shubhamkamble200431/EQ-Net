import argparse
import os
import re
import shutil

FILES = ("train_rvq.py", "pretrain.py", "finetune.py", "generate.py")


def convert(text, name, level):
    text = re.sub(r"\b840\b", "992", text)
    text = re.sub(r"\b105\b", "124", text)
    if name == "generate.py":
        marker = f'"delta", "{level}", [h.strip() for h in all_hyp], all_ref)'
        assert marker in text
        text = text.replace(marker, f'"delta", "{level}", [h.strip() for h in all_hyp], all_ref, lang="zh")')
        text = text.replace(f'/results/{level}_s{{SEED}}', f'/results/cofett_{level}_s{{SEED}}')
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", choices=["sentence", "word"], required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.level)
    os.makedirs(args.out, exist_ok=True)
    for name in FILES:
        with open(os.path.join(src, name)) as f:
            text = convert(f.read(), name, args.level)
        with open(os.path.join(args.out, name), "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
