"""
下载普通陈皮（非新会产地）图片样本
来源：四川大红袍陈皮、浙江温州蜜柑陈皮、福建福橘陈皮、广西陈皮等
"""
import os
import time
import hashlib
import requests
from PIL import Image
from io import BytesIO
import urllib.parse

# 输出目录
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "dataset_origin", "other_origin")
os.makedirs(OUTPUT_DIR, exist_ok=True)

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}

# 使用百度图片搜索普通陈皮
def download_from_baidu(keyword, max_images=200):
    """从百度图片搜索下载"""
    downloaded = 0
    session = requests.Session()
    session.headers.update(headers)

    print(f"\n搜索关键词: {keyword}")

    for pn in range(0, max_images * 30, 30):
        if downloaded >= max_images:
            break

        url = f"https://image.baidu.com/search/acjson?tn=resultjson_com&logid=1&word={urllib.parse.quote(keyword)}&pn={pn}&rn=30&ie=utf-8"

        try:
            resp = session.get(url, timeout=10)
            if resp.status_code != 200:
                continue

            data = resp.json()
            if "data" not in data:
                continue

            for item in data["data"]:
                if downloaded >= max_images:
                    break

                img_url = item.get("thumbURL") or item.get("middleURL") or item.get("objURL")
                if not img_url or not img_url.startswith("http"):
                    continue

                try:
                    img_resp = session.get(img_url, timeout=8)
                    if img_resp.status_code != 200:
                        continue

                    content_type = img_resp.headers.get("Content-Type", "")
                    if "image" not in content_type and not img_url.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
                        continue

                    img = Image.open(BytesIO(img_resp.content))
                    if img.mode != 'RGB':
                        img = img.convert('RGB')

                    # 过滤太小的图片
                    if img.width < 100 or img.height < 100:
                        continue

                    # 保存
                    img_hash = hashlib.md5(img_resp.content).hexdigest()[:12]
                    save_path = os.path.join(OUTPUT_DIR, f"other_{keyword}_{downloaded:03d}_{img_hash}.jpg")
                    img.save(save_path, "JPEG", quality=90)
                    downloaded += 1

                    if downloaded % 20 == 0:
                        print(f"  已下载 {downloaded}/{max_images}")

                except Exception as e:
                    continue

            time.sleep(0.5)

        except Exception as e:
            print(f"  请求失败: {e}")
            continue

    return downloaded


# 使用 Unsplash/Pexels 等免费图片网站
def download_from_unsplash(keyword, max_images=50):
    """从Unsplash下载（免费公开图片）"""
    downloaded = 0
    session = requests.Session()
    session.headers.update(headers)

    search_terms = {
        "dried orange peel": "dried+orange+peel",
        "tangerine peel dried": "tangerine+peel+dried",
        "chenpi": "chenpi",
        "dried citrus peel": "dried+citrus+peel",
    }

    for term, url_term in search_terms.items():
        if downloaded >= max_images:
            break

        url = f"https://unsplash.com/s/photos/{url_term}"

        try:
            resp = session.get(url, timeout=10)
            if resp.status_code != 200:
                continue
            # Unsplash需要JS渲染，这里用API方式
        except:
            continue

    return downloaded


# 使用 Pexels API（免费公开图片）
def download_from_pexels(max_images=100):
    """从Pexels下载柑橘皮相关图片"""
    downloaded = 0
    session = requests.Session()
    session.headers.update(headers)

    keywords = ["dried orange peel", "tangerine peel", "dried citrus", "chenpi"]

    for keyword in keywords:
        if downloaded >= max_images:
            break

        url = f"https://api.pexels.com/v1/search?query={urllib.parse.quote(keyword)}&per_page=80"

        try:
            resp = session.get(url, timeout=10)
            if resp.status_code != 200:
                continue

            data = resp.json()
            for photo in data.get("photos", []):
                if downloaded >= max_images:
                    break

                img_url = photo.get("src", {}).get("large")
                if not img_url:
                    continue

                try:
                    img_resp = session.get(img_url, timeout=10)
                    img = Image.open(BytesIO(img_resp.content))
                    if img.mode != 'RGB':
                        img = img.convert('RGB')

                    img_hash = hashlib.md5(img_resp.content).hexdigest()[:12]
                    save_path = os.path.join(OUTPUT_DIR, f"pexels_{downloaded:03d}_{img_hash}.jpg")
                    img.save(save_path, "JPEG", quality=90)
                    downloaded += 1

                except:
                    continue

            time.sleep(1)

        except Exception as e:
            continue

    return downloaded


if __name__ == "__main__":
    print("=" * 60)
    print("开始下载普通陈皮（非新会产地）图片")
    print(f"保存目录: {OUTPUT_DIR}")
    print("=" * 60)

    total = 0

    # 搜索不同产地的普通陈皮
    search_keywords = [
        "四川陈皮 大红袍",
        "浙江陈皮 温州蜜柑",
        "福建陈皮 福橘",
        "广西陈皮",
        "普通陈皮 非新会",
        "陈皮 药店",
        "川陈皮",
        "建陈皮",
    ]

    for kw in search_keywords:
        count = download_from_baidu(kw, max_images=80)
        total += count
        print(f"关键词 '{kw}' 下载 {count} 张")

    print(f"\n百度图片总计下载: {total} 张")

    # 统计最终数量
    final_count = len([f for f in os.listdir(OUTPUT_DIR) if f.endswith(('.jpg', '.jpeg', '.png'))])
    print(f"最终保存数量: {final_count} 张")
