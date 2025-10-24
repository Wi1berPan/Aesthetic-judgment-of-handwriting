import os
import time
import base64
from openai import OpenAI
from pathlib import Path

# 初始化客户端
client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

MODEL_NAME = "qwen3-vl-plus"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def image_to_base64(image_path: str) -> str:
    with open(image_path, "rb") as image_file:
        base64_str = base64.b64encode(image_file.read()).decode("utf-8")
    return base64_str

# 判断单张图片是否可辨认（严格标准版）
def judge_handwriting(image_path: str, target_char: str) -> str:
    """
    返回 'pos' 或 'neg'，采用严格判断标准
    """
    try:
        image_base64 = image_to_base64(image_path)
        # 获取图片格式（适配JPG/PNG等，避免格式不匹配问题）
        img_suffix = Path(image_path).suffix.lstrip(".").lower()
        img_format = "jpeg" if img_suffix == "jpg" else img_suffix  # 统一jpg为jpeg格式
        
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                f"url": f"data:image/{img_format};base64,{image_base64}"
                            },
                        },
                        {
                            "type": "text",
                            "text": (
                                f"这是一张手写汉字图片，预期目标字是“{target_char}”。请严格判断：\n"
                                "1. 字迹是否**基本清晰完整**？笔画无严重模糊、断裂、重叠或缺失；\n"
                                "2. 结构是否**基本符合标准写法**？无关键部件（如偏旁、部首）变形、颠倒或遗漏；\n"
                                "3. 整体是否**基本无歧义**？任何具备基础汉字认知的人，无需猜测即可明确识别为“{target_char}”。\n"
                                "满足以上所有条件，仅回答“pos”；若任意一条不满足（如模糊、结构错、需猜测），仅回答“neg”。"
                            ),
                        },
                    ],
                }
            ],
            max_tokens=10,
            temperature=0.0,  # 温度设为0，确保判断逻辑稳定，无随机波动
        )
        answer = completion.choices[0].message.content.strip().lower()
        if "pos" in answer and len(answer) <= 3:  # 限制长度，避免模型额外输出解释
            return "pos"
        elif "neg" in answer and len(answer) <= 3:
            return "neg"
        else:
            print(f"⚠️ 模型返回异常内容: {answer}，默认标记为 neg")
            return "neg"
    except Exception as e:
        print(f"❌ 调用 API 出错（图片 {image_path}）: {e}")
        return "neg"

def process_datasets(root_dir: str = "datasets"):
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"目录 {root_dir} 不存在")

    for char_dir in root.iterdir():
        if not char_dir.is_dir():
            continue

        target_char = char_dir.name[0] if char_dir.name else "?"
        print(f"\n📁 正在处理汉字文件夹: {char_dir.name} (目标字: {target_char})")

        for img_path in char_dir.iterdir():
            if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if img_path.name.startswith(("pos_", "neg_")):
                continue

            print(f"  🖼️  处理图片: {img_path.name}")
            label = judge_handwriting(str(img_path), target_char)

            new_name = f"{label}_{img_path.name}"
            new_path = img_path.parent / new_name
            try:
                img_path.rename(new_path)
                print(f"    ✅ 重命名为: {new_name}")
            except Exception as e:
                print(f"    ❌ 重命名失败: {e}")

            time.sleep(1.5)  # 适当延长等待时间，适配严格判断可能带来的API处理延迟

if __name__ == "__main__":
    process_datasets("qwen_test_datasets")