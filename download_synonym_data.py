# download_synonym_data.py - 下载同义词和语义层级数据集
import os
import json
import gzip
import shutil
import ssl
import requests
from pathlib import Path

# 禁用 SSL 验证（仅用于解决某些源证书问题）
ssl._create_default_https_context = ssl._create_unverified_context


def download_file(url, filename, desc=""):
    """使用 requests 下载文件并显示进度"""
    print(f"正在下载 {desc}...")
    print(f"URL: {url}")

    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()

        total_size = int(response.headers.get('content-length', 0))
        block_size = 8192
        downloaded = 0

        with open(filename, 'wb') as f:
            for chunk in response.iter_content(chunk_size=block_size):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        percent = (downloaded / total_size) * 100
                        print(f"\r进度: {percent:.1f}%", end='')

        print(f"\n✓ 下载完成: {filename}")
        return True
    except Exception as e:
        print(f"\n✗ 下载失败: {e}")
        return False


def download_wordnet():
    """使用 NLTK 方式获取 WordNet（最稳定）"""
    data_dir = 'data/wordnet'
    os.makedirs(data_dir, exist_ok=True)

    print("  WordNet 推荐通过 NLTK 库获取：")
    print("  pip install nltk")
    print("  python -c \"import nltk; nltk.download('wordnet')\"")

    # 可选：尝试下载 Princeton 官方数据（可能较慢）
    wn_file = {
        'name': 'WordNet 3.1 数据包',
        'url': 'https://wordnetcode.princeton.edu/wn3.1.dict.tar.gz',
        'filename': os.path.join(data_dir, 'wordnet.tar.gz')
    }

    if not os.path.exists(wn_file['filename']):
        if download_file(wn_file['url'], wn_file['filename'], wn_file['name']):
            try:
                import tarfile
                with tarfile.open(wn_file['filename'], 'r:gz') as tar:
                    tar.extractall(data_dir)
                print(f"  ✓ 已解压到 {data_dir}")
            except Exception as e:
                print(f"  ✗ 解压失败: {e}")
    else:
        print(f"✓ {wn_file['name']} 已存在")


def download_ppdb():
    """PPDB 数据源（目前官方链接失效，给出替代方案）"""
    data_dir = 'data/ppdb'
    os.makedirs(data_dir, exist_ok=True)

    print("  PPDB 官方下载链接已失效，建议使用以下替代方案：")
    print("  1. 访问 https://paraphrase.org 查找最新数据")
    print("  2. 使用内置同义词库（见步骤5）")

    # 尝试使用 Archive.org 备份（可能较慢或不稳定）
    ppdb_files = [
        {
            'name': 'PPDB 精简版（备份）',
            'url': 'https://web.archive.org/web/20230101000000/https://nlp.stanford.edu/~lmthang/data/ppdb/ppdb-2.0-s-lexical.gz',
            'filename': os.path.join(data_dir, 'ppdb-lexical.gz')
        }
    ]

    for f in ppdb_files:
        if os.path.exists(f['filename']):
            print(f"✓ {f['name']} 已存在")
            continue
        if download_file(f['url'], f['filename'], f['name']):
            try:
                output_file = f['filename'].replace('.gz', '')
                with gzip.open(f['filename'], 'rb') as f_in:
                    with open(output_file, 'wb') as f_out:
                        shutil.copyfileobj(f_in, f_out)
                print(f"  ✓ 已解压到 {output_file}")
            except Exception as e:
                print(f"  ✗ 解压失败: {e}")


def download_hypernym_data():
    """上位词数据：使用可用的 GitHub 镜像"""
    data_dir = 'data/hierarchy'
    os.makedirs(data_dir, exist_ok=True)

    # 使用已知可用的 WordNet 层级数据源
    hypernym_files = [
        {
            'name': 'WordNet 上位词关系',
            'url': 'https://raw.githubusercontent.com/wordnet/wordnet/master/dict/hypernyms',
            'filename': os.path.join(data_dir, 'hypernyms.txt')
        }
    ]

    for f in hypernym_files:
        if os.path.exists(f['filename']):
            print(f"✓ {f['name']} 已存在")
            continue
        download_file(f['url'], f['filename'], f['name'])


def download_chinese_synonym_data():
    """中文同义词数据（使用可用的镜像源）"""
    data_dir = 'data/chinese'
    os.makedirs(data_dir, exist_ok=True)

    chinese_files = [
        {
            'name': '中文同义词词林',
            'url': 'https://gitee.com/fighting41love/funNLP/raw/master/data/%E5%90%8C%E4%B9%89%E8%AF%8D%E8%AF%8D%E6%9E%97.txt',
            'filename': os.path.join(data_dir, 'cilin_synonyms.txt')
        }
    ]

    for f in chinese_files:
        if os.path.exists(f['filename']):
            print(f"✓ {f['name']} 已存在")
            continue
        download_file(f['url'], f['filename'], f['name'])


def create_builtin_synonym_data():
    """创建内置的同义词和层级数据（作为备用）"""
    data_dir = 'data'
    os.makedirs(data_dir, exist_ok=True)

    builtin_synonyms = {
        'teacher': ['educator', 'instructor', 'professor', 'lecturer', 'tutor'],
        'student': ['pupil', 'learner', 'scholar', 'apprentice', 'trainee'],
        'good': ['excellent', 'superb', 'outstanding', 'fine', 'great'],
        'bad': ['poor', 'terrible', 'awful', 'horrible', 'dreadful'],
        'big': ['large', 'huge', 'enormous', 'vast', 'immense'],
        'small': ['little', 'tiny', 'miniature', 'compact', 'minuscule'],
        'important': ['significant', 'crucial', 'vital', 'essential', 'critical'],
        'easy': ['simple', 'effortless', 'straightforward', 'uncomplicated'],
        'difficult': ['hard', 'challenging', 'tough', 'arduous', 'demanding']
    }

    semantic_hierarchy = {
        'teacher': 'educator',
        'educator': 'professional',
        'professional': 'worker',
        'worker': 'person',
        'student': 'learner',
        'learner': 'person',
        'school': 'institution',
        'institution': 'organization',
        'book': 'publication',
        'publication': 'medium',
        'medium': 'artifact',
        'artifact': 'object'
    }

    with open(os.path.join(data_dir, 'builtin_synonyms.json'), 'w', encoding='utf-8') as f:
        json.dump(builtin_synonyms, f, ensure_ascii=False, indent=2)
    print(f"✓ 内置同义词数据已保存: {len(builtin_synonyms)} 个词条")

    with open(os.path.join(data_dir, 'semantic_hierarchy.json'), 'w', encoding='utf-8') as f:
        json.dump(semantic_hierarchy, f, ensure_ascii=False, indent=2)
    print(f"✓ 语义层级数据已保存: {len(semantic_hierarchy)} 个关系")

    # 创建使用说明
    readme = (
        "# 同义词数据集使用说明\n\n"
        "## 推荐方式：使用 NLTK WordNet\n"
        "```bash\n"
        "pip install nltk\n"
        "python -c \"import nltk; nltk.download('wordnet')\"\n"
        "```\n"
        "```python\n"
        "from nltk.corpus import wordnet as wn\n"
        "synonyms = wn.synsets('good')\n"
        "for syn in synonyms:\n"
        "    print(syn.name(), syn.definition())\n"
        "```\n\n"
        "## 内置备用数据\n"
        "- `builtin_synonyms.json`: 基础同义词词典\n"
        "- `semantic_hierarchy.json`: 语义层级关系\n"
    )

    with open(os.path.join(data_dir, 'README.md'), 'w', encoding='utf-8') as f:
        f.write(readme)
    print("✓ 使用说明已保存到 data/README.md")


def main():
    print("=" * 60)
    print("📚 同义词和语义层级数据集下载工具")
    print("=" * 60)

    os.makedirs('data', exist_ok=True)

    # 检查是否安装 requests
    try:
        import requests
    except ImportError:
        print("\n❌ 缺少 requests 库，正在安装...")
        os.system("pip install requests")
        import requests

    print("\n1. WordNet 数据（推荐使用 NLTK）")
    download_wordnet()

    print("\n2. PPDB 同义词数据（链接已失效，跳过）")
    download_ppdb()

    print("\n3. 语义层级数据")
    download_hypernym_data()

    print("\n4. 中文同义词数据")
    download_chinese_synonym_data()

    print("\n5. 创建内置备用数据")
    create_builtin_synonym_data()

    print("\n" + "=" * 60)
    print("✅ 处理完成！")
    print("=" * 60)
    print("\n💡 强烈推荐安装并使用 NLTK WordNet：")
    print("   pip install nltk")
    print("   python -c \"import nltk; nltk.download('wordnet')\"")


if __name__ == '__main__':
    main()