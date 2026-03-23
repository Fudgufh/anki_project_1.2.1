# test_word_network.py - 测试语义网络功能
from synonym_manager import SynonymManager


def test_word_network():
    """测试单词语义网络"""
    print("=" * 70)
    print("测试单词语义网络功能")
    print("=" * 70)

    sm = SynonymManager()

    test_words = ['cat', 'teacher', 'learn']

    for word in test_words:
        print(f"\n{'=' * 60}")
        print(f"单词: {word}")
        print(f"{'=' * 60}")

        # 获取完整信息
        info = sm.get_complete_word_info(word)

        # 汉语释义
        if info['chinese_meanings']:
            print(f"🇨🇳 汉语释义: {', '.join(info['chinese_meanings'])}")

        # 同义词
        if info['synonyms']:
            print(f"🔄 同义词: {', '.join(info['synonyms'])}")

        # 上位词
        if info['hypernyms']:
            print(f"⬆️ 上位词: {' → '.join(info['hypernyms'])}")

        # 下位词
        if info['hyponyms']:
            print(f"⬇️ 下位词: {', '.join(info['hyponyms'])}")

        # 相关词
        if info['related_words']:
            print(f"🔗 相关词: {', '.join(info['related_words'])}")

        # 语义链
        if len(info['semantic_chain']) > 1:
            print(f"🔗 语义链: {' → '.join(info['semantic_chain'])}")

        # 语义网络节点统计
        network = info['semantic_network']
        print(f"\n📊 语义网络统计:")
        print(f"   节点数: {len(network['nodes'])}")
        print(f"   关系数: {len(network['edges'])}")
        print(f"   上位词: {len(network['hypernyms'])} 个")
        print(f"   下位词: {len(network['hyponyms'])} 个")
        print(f"   同义词: {len(network['synonyms'])} 个")

        print()


if __name__ == '__main__':
    test_word_network()