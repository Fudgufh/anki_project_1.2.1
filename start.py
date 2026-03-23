# start.py - 完整的启动脚本
import subprocess
import sys
import os
import webbrowser
import time
import threading


def main():
    print("=" * 60)
    print("🚀 深度语义英语学习系统 v4.0")
    print("=" * 60)
    print("功能特性:")
    print("  ✓ 用户登录/注册系统")
    print("  ✓ 随机词汇学习")
    print("  ✓ 词汇记录与统计")
    print("  ✓ 句子深度分析")
    print("  ✓ WordNet语义查询")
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

    # 创建数据目录
    os.makedirs('data', exist_ok=True)

    # 启动服务器
    print("\n🌐 启动服务器...")
    print("  访问地址: http://127.0.0.1:5000/app")
    print("  默认测试账号: demo / demo 或 guest / guest")
    print("  按 Ctrl+C 停止服务器")
    print("=" * 60)

    # 自动打开浏览器
    def open_browser():
        time.sleep(2)
        webbrowser.open('http://127.0.0.1:5000/app')

    threading.Thread(target=open_browser, daemon=True).start()

    # 启动 Flask 应用
    subprocess.check_call([sys.executable, "app.py"])


if __name__ == '__main__':
    main()