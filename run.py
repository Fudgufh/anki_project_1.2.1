# run.py - 启动脚本
import subprocess
import sys
import os
import webbrowser
import time


def main():
    """启动系统"""
    print("=" * 60)
    print("🚀 基于WordNet的深度语义英语学习系统 v3.0")
    print("核心特性:")
    print("  ✓ 完全基于 WordNet 数据源")
    print("  ✓ 同义词、上位词、下位词查询")
    print("  ✓ 反义词、部分-整体关系查询")
    print("  ✓ 语义链生成")
    print("  ✓ 语法验证增强")
    print("=" * 60)

    # 检查并安装依赖
    print("\n📦 检查依赖...")
    try:
        import nltk
        import flask
        print("✓ 核心依赖已安装")

        # 确保 WordNet 已下载
        try:
            nltk.data.find('corpora/wordnet')
            print("✓ WordNet 数据已存在")
        except LookupError:
            print("📥 正在下载 WordNet 数据...")
            nltk.download('wordnet')
            nltk.download('omw-1.4')
            print("✓ WordNet 下载完成")

    except ImportError as e:
        print(f"⚠️ 缺少依赖: {e}")
        print("正在安装依赖...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])

    # 测试 WordNet
    print("\n📚 测试 WordNet...")
    try:
        from nltk.corpus import wordnet as wn

        test_word = 'teacher'
        synsets = wn.synsets(test_word)
        if synsets:
            print(f"✓ WordNet 测试成功: {test_word} 有 {len(synsets)} 个词义")
            # 测试同义词
            synonyms = []
            for syn in synsets[:2]:
                for lemma in syn.lemmas():
                    if lemma.name().replace('_', ' ') != test_word:
                        synonyms.append(lemma.name().replace('_', ' '))
            if synonyms:
                print(f"  同义词示例: {', '.join(synonyms[:3])}")
        else:
            print(f"⚠️ WordNet 测试: {test_word} 未找到")
    except Exception as e:
        print(f"⚠️ WordNet 测试失败: {e}")

    # 启动服务器
    print("\n🌐 启动服务器...")
    print("  访问地址: http://127.0.0.1:5000")
    print("  按 Ctrl+C 停止服务器")
    print("=" * 60)

    # 自动打开浏览器
    def open_browser():
        time.sleep(2)
        webbrowser.open('http://127.0.0.1:5000')

    import threading
    threading.Thread(target=open_browser, daemon=True).start()

    # 启动 Flask 应用
    subprocess.check_call([sys.executable, "app.py"])


if __name__ == '__main__':
    main()