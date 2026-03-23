# download_datasets.py - 数据集下载工具
import urllib.request
import os
import gzip
import shutil


def download_file(url, filename, desc=""):
    """下载文件并显示进度"""
    print(f"正在下载 {desc}...")
    print(f"URL: {url}")

    def reporthook(block_num, block_size, total_size):
        downloaded = block_num * block_size
        percent = min(downloaded * 100 / total_size, 100)
        print(f"\r进度: {percent:.1f}%", end='')

    try:
        urllib.request.urlretrieve(url, filename, reporthook)
        print(f"\n✓ 下载完成: {filename}")
        return True
    except Exception as e:
        print(f"\n✗ 下载失败: {e}")
        return False


def setup_datasets():
    """设置所有数据集"""
    data_dir = 'data'
    os.makedirs(data_dir, exist_ok=True)

    datasets = [
        {
            'name': 'SUBTLEXus词频数据',
            'url': 'https://raw.githubusercontent.com/chrplr/openlexicon/master/datasets-info/SUBTLEX-US/SUBTLEXus74286wordstextversion.tsv',
            'filename': os.path.join(data_dir, 'subtlexus.tsv'),
            'desc': '美国英语词频数据（74,286词）'
        },
        {
            'name': 'SUBTLEXus（带词性）',
            'url': 'https://raw.githubusercontent.com/chrplr/openlexicon/master/datasets-info/SUBTLEX-US/SUBTLEXfreqPoS.tsv',
            'filename': os.path.join(data_dir, 'subtlexus_pos.tsv'),
            'desc': '带词性标注的词频数据'
        }
    ]

    for ds in datasets:
        if os.path.exists(ds['filename']):
            print(f"✓ {ds['name']} 已存在")
            continue

        success = download_file(ds['url'], ds['filename'], ds['desc'])

        # 如果是gzip文件，解压
        if success and ds['filename'].endswith('.gz'):
            with gzip.open(ds['filename'], 'rb') as f_in:
                with open(ds['filename'][:-3], 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
            print(f"✓ 解压完成: {ds['filename'][:-3]}")

    print("\n数据集设置完成！")


if __name__ == '__main__':
    setup_datasets()