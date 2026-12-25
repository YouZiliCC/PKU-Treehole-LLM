#!/usr/bin/env python3
"""
Interactive CLI Demo for Qwen3.8-27B-Treehole (supports both Text Chat and Multimodal Vision!)
Works on sc4 (A100 80GB) OR locally on NVIDIA GB10 (128GB unified memory).

Usage:
  # Text chat
  python chat_treehole.py --model_path /path/to/Qwen3.8-27B --adapter_path /path/to/final_adapter

  # Multimodal "看图树洞锐评"
  python chat_treehole.py --image /path/to/photo.jpg --prompt "刚拍的图，洞友们怎么评价？"
"""

import os
import argparse
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from peft import PeftModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/mnt/zhitai/yzl/pku_treehole/models/Qwen3.8-27B")
    parser.add_argument("--adapter_path", default="/mnt/zhitai/yzl/pku_treehole/outputs/ckpt_stage2_sft/final_adapter")
    parser.add_argument("--image", default="", help="Optional image path for single-turn multimodal demo")
    parser.add_argument("--prompt", default="", help="Optional single-turn prompt")
    parser.add_argument("--system", default="", help="Optional system prompt (empty works naturally!)")
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    args = parser.parse_args()

    print(f"Loading Qwen3.8-27B from {args.model_path}...", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_path)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
        device_map="auto",
    )
    if args.adapter_path and os.path.exists(args.adapter_path):
        print(f"Loading Treehole LoRA adapter from {args.adapter_path}...", flush=True)
        model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()

    def reply(messages, images=None):
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        if images:
            enc = processor(text=[text], images=images, return_tensors="pt").to(model.device)
        else:
            enc = processor(text=[text], return_tensors="pt").to(model.device)
        in_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=(args.temperature > 0.05),
                temperature=args.temperature if args.temperature > 0.05 else None,
                top_p=0.9 if args.temperature > 0.05 else None,
                pad_token_id=processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id,
            )
        return processor.batch_decode(gen[:, in_len:], skip_special_tokens=True)[0].strip()

    if args.prompt or args.image:
        msgs = [{"role": "system", "content": args.system}] if args.system else []
        imgs = None
        if args.image:
            im = Image.open(args.image).convert("RGB")
            im.thumbnail((672, 672))
            imgs = [im]
            msgs.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": args.prompt or "洞友们看看这张图咋评价？"}]})
        else:
            msgs.append({"role": "user", "content": args.prompt})
        print("\n[洞友回复]:", reply(msgs, imgs))
        return

    print("\n=== 北大树洞小助手 (Qwen3.8-27B-Treehole) ===")
    print("输入内容直接聊天；输入 /img <图片路径> <文字> 发送图片；输入 /clear 清空对话；/quit 退出。\n")
    history = [{"role": "system", "content": args.system}] if args.system else []
    pending_images = []
    while True:
        try:
            u = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not u:
            continue
        if u in ("/quit", "/exit"):
            break
        if u == "/clear":
            history = [{"role": "system", "content": args.system}] if args.system else []
            pending_images = []
            print("(已清空对话)\n")
            continue
        if u.startswith("/img "):
            parts = u.split(" ", 2)
            img_p = parts[1]
            txt = parts[2] if len(parts) > 2 else "洞友们看看这图咋评价？"
            if not os.path.exists(img_p):
                print(f"找不到图片: {img_p}")
                continue
            im = Image.open(img_p).convert("RGB")
            im.thumbnail((672, 672))
            pending_images.append(im)
            history.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": txt}]})
        else:
            history.append({"role": "user", "content": u})
        ans = reply(history, pending_images if pending_images else None)
        print(f"洞友: {ans}\n")
        history.append({"role": "assistant", "content": ans})


if __name__ == "__main__":
    main()
