# test_synonym.py - 测试同义词管理功能
from synonym_manager import SynonymManager


def test_synonym_manager():
    """测试同义词管理器"""
    print("=" * 60)
    print("测试同义词管理器")
    print("=" * 60)

    sm = SynonymManager()

    # 测试单词列表
    test_words = ['teacher', 'student', 'cat', 'dog', 'learn', 'good', 'big', 'happy']

    for word in test_words:
        print(f"\n{'=' * 50}")
        print(f"单词: {word}")
        print(f"{'=' * 50}")

        # 获取同义词
        synonyms = sm.get_synonyms(word, limit=8)
        print(f"同义词: {', '.join(synonyms) if synonyms else '无'}")

        # 获取上位词（语义扩大）
        hypernyms = sm.get_hypernyms(word, levels=4)
        if hypernyms:
            print(f"上位词 (语义扩大): {' → '.join(hypernyms)}")
        else:
            print("上位词: 无")

        # 获取下位词（语义缩小）
        hyponyms = sm.get_hyponyms(word, limit=3)
        if hyponyms:
            print(f"下位词 (语义缩小): {', '.join(hyponyms)}")

        # 获取语义链
        chain = sm.get_semantic_chain(word, max_depth=5)
        if len(chain) > 1:
            print(f"语义链: {' → '.join(chain)}")

    # 测试句子扩展
    print(f"\n{'=' * 60}")
    print("测试句子语义扩大扩展")
    print(f"{'=' * 60}")

    test_sentences = [
        "The teacher teaches students.",
        "A cat catches a mouse.",
        "Students are learning English.",
        "The big dog runs fast."
    ]

    for sentence in test_sentences:
        print(f"\n原句: {sentence}")
        expansions = sm.expand_sentence_hypernyms(sentence, max_expansions=3)
        if expansions:
            for exp in expansions:
                print(f"  → {exp['text']}")
                print(f"     ({exp['reason']})")
        else:
            print("  → 无可扩展的词汇")

    # 测试语义关系查找
    print(f"\n{'=' * 60}")
    print("测试语义关系查找")
    print(f"{'=' * 60}")

    test_pairs = [
        ('cat', 'animal'),
        ('teacher', 'educator'),
        ('student', 'learner'),
        ('big', 'large'),
        ('dog', 'cat'),
    ]

    for w1, w2 in test_pairs:
        relation = sm.find_semantic_relation(w1, w2)
        print(f"{w1} 和 {w2} 的关系: {relation or '无直接关系'}")

    print(f"\n{'=' * 60}")
    print("测试完成！")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    test_synonym_manager()