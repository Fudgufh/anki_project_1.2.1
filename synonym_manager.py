# synonym_manager.py - 修复版，添加 get_word_info 方法
import os
import json
import re
from typing import List, Dict, Optional, Tuple
import random


class SynonymManager:
    """同义词管理器 - 完全基于 NLTK WordNet 作为数据源"""

    def __init__(self, data_dir='data'):
        self.data_dir = data_dir
        self.wordnet_available = False
        self.wn = None

        # 初始化 NLTK WordNet（作为唯一数据源）
        self._init_wordnet()

        # 如果WordNet不可用，抛出异常
        if not self.wordnet_available:
            print("警告: WordNet 未安装或无法加载")
            print("请运行: python -m nltk.downloader wordnet")

    def _init_wordnet(self):
        """初始化 NLTK WordNet"""
        try:
            import nltk
            # 检查并下载 WordNet
            try:
                nltk.data.find('corpora/wordnet')
            except LookupError:
                print("正在下载 WordNet 数据...")
                nltk.download('wordnet', quiet=False)
                nltk.download('omw-1.4', quiet=True)

            from nltk.corpus import wordnet as wn
            self.wn = wn
            self.wordnet_available = True
            print("✓ WordNet 已加载，将提供丰富的同义词和语义关系")
        except Exception as e:
            print(f"✗ WordNet 加载失败: {e}")
            print("请安装 WordNet: python -m nltk.downloader wordnet")
            self.wordnet_available = False

    def _get_pos_map(self, pos: str = None) -> List:
        """获取WordNet词性映射"""
        if pos == 'noun':
            return [self.wn.NOUN]
        elif pos == 'verb':
            return [self.wn.VERB]
        elif pos == 'adj':
            return [self.wn.ADJ]
        elif pos == 'adv':
            return [self.wn.ADV]
        elif pos is None:
            return [self.wn.NOUN, self.wn.VERB, self.wn.ADJ, self.wn.ADV]
        else:
            return []

    def get_synonyms(self, word: str, pos: str = None, limit: int = 10) -> List[str]:
        """
        获取单词的同义词（完全基于WordNet）

        Args:
            word: 查询的单词
            pos: 词性限制 ('noun', 'verb', 'adj', 'adv')
            limit: 返回数量限制

        Returns:
            同义词列表
        """
        if not self.wordnet_available:
            return []

        word_lower = word.lower()
        synonyms_set = set()

        try:
            # 获取词性列表
            pos_list = self._get_pos_map(pos)

            for wordnet_pos in pos_list:
                synsets = self.wn.synsets(word_lower, pos=wordnet_pos)

                for syn in synsets[:5]:  # 限制每个synset的数量
                    for lemma in syn.lemmas():
                        lemma_name = lemma.name().replace('_', ' ')
                        if lemma_name.lower() != word_lower:
                            synonyms_set.add(lemma_name)

                    # 也获取反义词的反义词（有时能获得更多同义词）
                    for lemma in syn.lemmas():
                        for ant in lemma.antonyms():
                            ant_name = ant.name().replace('_', ' ')
                            if ant_name.lower() != word_lower:
                                synonyms_set.add(ant_name)
        except Exception as e:
            print(f"获取同义词时出错 {word}: {e}")

        # 按长度排序，优先返回较短的常用词
        result = list(synonyms_set)
        result.sort(key=len)

        return result[:limit]

    def get_hypernyms(self, word: str, pos: str = None, levels: int = 3) -> List[str]:
        """
        获取上位词（语义扩大 - 更抽象）
        完全基于WordNet的hypernym关系

        Args:
            word: 查询的单词
            pos: 词性限制
            levels: 返回的层级数

        Returns:
            上位词列表
        """
        if not self.wordnet_available:
            return []

        word_lower = word.lower()
        hypernyms = []

        try:
            pos_list = self._get_pos_map(pos)

            for wordnet_pos in pos_list:
                synsets = self.wn.synsets(word_lower, pos=wordnet_pos)

                for syn in synsets[:3]:
                    # 获取直接上位词
                    direct_hypernyms = syn.hypernyms()

                    for hyper in direct_hypernyms[:levels]:
                        name = hyper.lemmas()[0].name().replace('_', ' ')
                        if name.lower() not in [h.lower() for h in hypernyms]:
                            hypernyms.append(name)

                        # 继续获取上位词的上位词（递归直到达到levels）
                        if len(hypernyms) < levels:
                            self._collect_hypernyms_recursive(hyper, hypernyms, levels)

                    # 也获取实例上位词（如具体人物、地点等）
                    for hyper in syn.instance_hypernyms()[:levels]:
                        name = hyper.lemmas()[0].name().replace('_', ' ')
                        if name.lower() not in [h.lower() for h in hypernyms]:
                            hypernyms.append(name)
        except Exception as e:
            print(f"获取上位词时出错 {word}: {e}")

        # 去重并限制数量
        seen = set()
        unique_hypernyms = []
        for h in hypernyms:
            h_lower = h.lower()
            if h_lower not in seen:
                seen.add(h_lower)
                unique_hypernyms.append(h)

        return unique_hypernyms[:levels]

    def _collect_hypernyms_recursive(self, synset, hypernyms: List[str], max_levels: int):
        """递归收集上位词"""
        if len(hypernyms) >= max_levels:
            return

        try:
            for hyper in synset.hypernyms()[:1]:  # 每条路径只取一个
                name = hyper.lemmas()[0].name().replace('_', ' ')
                if name.lower() not in [h.lower() for h in hypernyms]:
                    hypernyms.append(name)
                    if len(hypernyms) < max_levels:
                        self._collect_hypernyms_recursive(hyper, hypernyms, max_levels)
        except Exception:
            pass

    def get_hyponyms(self, word: str, pos: str = None, limit: int = 5) -> List[str]:
        """
        获取下位词（语义缩小 - 更具体）
        完全基于WordNet的hyponym关系

        Args:
            word: 查询的单词
            pos: 词性限制
            limit: 返回数量限制

        Returns:
            下位词列表
        """
        if not self.wordnet_available:
            return []

        word_lower = word.lower()
        hyponyms = []

        try:
            pos_list = self._get_pos_map(pos)

            for wordnet_pos in pos_list:
                synsets = self.wn.synsets(word_lower, pos=wordnet_pos)

                for syn in synsets[:3]:
                    # 获取直接下位词
                    for hypo in syn.hyponyms()[:limit]:
                        name = hypo.lemmas()[0].name().replace('_', ' ')
                        if name.lower() not in [h.lower() for h in hyponyms]:
                            hyponyms.append(name)

                    # 获取实例下位词
                    for hypo in syn.instance_hyponyms()[:limit]:
                        name = hypo.lemmas()[0].name().replace('_', ' ')
                        if name.lower() not in [h.lower() for h in hyponyms]:
                            hyponyms.append(name)
        except Exception as e:
            print(f"获取下位词时出错 {word}: {e}")

        return hyponyms[:limit]

    def get_meronyms(self, word: str, pos: str = None, limit: int = 5) -> List[str]:
        """
        获取部分词（meronyms）- 表示整体-部分关系
        如: "finger" 是 "hand" 的 meronym

        Args:
            word: 查询的单词
            pos: 词性限制
            limit: 返回数量限制

        Returns:
            部分词列表
        """
        if not self.wordnet_available:
            return []

        word_lower = word.lower()
        meronyms = []

        try:
            pos_list = self._get_pos_map(pos)

            for wordnet_pos in pos_list:
                synsets = self.wn.synsets(word_lower, pos=wordnet_pos)

                for syn in synsets[:3]:
                    # 获取部分关系
                    for part in syn.part_meronyms()[:limit]:
                        name = part.lemmas()[0].name().replace('_', ' ')
                        if name.lower() not in [h.lower() for h in meronyms]:
                            meronyms.append(name)

                    for part in syn.substance_meronyms()[:limit]:
                        name = part.lemmas()[0].name().replace('_', ' ')
                        if name.lower() not in [h.lower() for h in meronyms]:
                            meronyms.append(name)

                    for part in syn.member_meronyms()[:limit]:
                        name = part.lemmas()[0].name().replace('_', ' ')
                        if name.lower() not in [h.lower() for h in meronyms]:
                            meronyms.append(name)
        except Exception as e:
            print(f"获取部分词时出错 {word}: {e}")

        return meronyms[:limit]

    def get_holonyms(self, word: str, pos: str = None, limit: int = 5) -> List[str]:
        """
        获取整体词（holonyms）- 表示部分-整体关系
        如: "hand" 是 "finger" 的 holonym

        Args:
            word: 查询的单词
            pos: 词性限制
            limit: 返回数量限制

        Returns:
            整体词列表
        """
        if not self.wordnet_available:
            return []

        word_lower = word.lower()
        holonyms = []

        try:
            pos_list = self._get_pos_map(pos)

            for wordnet_pos in pos_list:
                synsets = self.wn.synsets(word_lower, pos=wordnet_pos)

                for syn in synsets[:3]:
                    # 获取整体关系
                    for whole in syn.part_holonyms()[:limit]:
                        name = whole.lemmas()[0].name().replace('_', ' ')
                        if name.lower() not in [h.lower() for h in holonyms]:
                            holonyms.append(name)

                    for whole in syn.substance_holonyms()[:limit]:
                        name = whole.lemmas()[0].name().replace('_', ' ')
                        if name.lower() not in [h.lower() for h in holonyms]:
                            holonyms.append(name)

                    for whole in syn.member_holonyms()[:limit]:
                        name = whole.lemmas()[0].name().replace('_', ' ')
                        if name.lower() not in [h.lower() for h in holonyms]:
                            holonyms.append(name)
        except Exception as e:
            print(f"获取整体词时出错 {word}: {e}")

        return holonyms[:limit]

    def get_antonyms(self, word: str, pos: str = None, limit: int = 5) -> List[str]:
        """
        获取反义词
        完全基于WordNet的antonym关系

        Args:
            word: 查询的单词
            pos: 词性限制
            limit: 返回数量限制

        Returns:
            反义词列表
        """
        if not self.wordnet_available:
            return []

        word_lower = word.lower()
        antonyms = set()

        try:
            pos_list = self._get_pos_map(pos)

            for wordnet_pos in pos_list:
                synsets = self.wn.synsets(word_lower, pos=wordnet_pos)

                for syn in synsets[:3]:
                    for lemma in syn.lemmas():
                        for ant in lemma.antonyms():
                            ant_name = ant.name().replace('_', ' ')
                            if ant_name.lower() != word_lower:
                                antonyms.add(ant_name)
        except Exception as e:
            print(f"获取反义词时出错 {word}: {e}")

        result = list(antonyms)
        result.sort()
        return result[:limit]

    def get_semantic_chain(self, word: str, max_depth: int = 6, pos: str = None) -> List[str]:
        """
        获取语义链（从具体到抽象的完整路径，基于WordNet）

        Args:
            word: 起始单词
            max_depth: 最大深度
            pos: 词性限制

        Returns:
            语义链列表
        """
        if not self.wordnet_available:
            return [word]

        chain = [word]
        current = word

        for _ in range(max_depth - 1):
            hypernyms = self.get_hypernyms(current, pos, levels=1)
            if hypernyms:
                next_word = hypernyms[0]
                if next_word.lower() != current.lower() and next_word not in chain:
                    chain.append(next_word)
                    current = next_word
                else:
                    break
            else:
                break

        return chain

    def get_all_semantic_relations(self, word: str, pos: str = None) -> Dict:
        """
        获取单词的所有语义关系（完全基于WordNet）

        Args:
            word: 查询的单词
            pos: 词性限制

        Returns:
            包含所有语义关系的字典
        """
        return {
            'word': word,
            'synonyms': self.get_synonyms(word, pos, limit=10),
            'antonyms': self.get_antonyms(word, pos, limit=5),
            'hypernyms': self.get_hypernyms(word, pos, levels=5),
            'hyponyms': self.get_hyponyms(word, pos, limit=5),
            'meronyms': self.get_meronyms(word, pos, limit=5),
            'holonyms': self.get_holonyms(word, pos, limit=5),
            'semantic_chain': self.get_semantic_chain(word, max_depth=6, pos=pos),
            'wordnet_available': self.wordnet_available
        }

    def get_word_info(self, word: str, pos: str = None) -> Dict:
        """
        获取单词的完整信息（完全基于WordNet）
        这是主要的接口方法

        Args:
            word: 查询的单词
            pos: 词性限制

        Returns:
            包含单词完整信息的字典
        """
        return self.get_all_semantic_relations(word, pos)



    def expand_sentence_hypernyms(self, sentence: str, max_expansions: int = 5) -> List[Dict]:
            """
            对句子中的词汇进行语义扩大扩展（基于WordNet）

            Args:
                sentence: 原始句子
                max_expansions: 最大扩展数量

            Returns:
                扩展后的句子列表
            """
            if not self.wordnet_available:
                return []

            expansions = []
            # 提取单词（排除常见停用词）
            words = re.findall(r'\b[a-zA-Z]+\b', sentence)

            # 停用词列表（不进行扩展的词）
            stop_words = {'a', 'an', 'the', 'is', 'am', 'are', 'was', 'were', 'be', 'been', 'being',
                          'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them',
                          'my', 'your', 'his', 'her', 'its', 'our', 'their',
                          'to', 'for', 'in', 'on', 'at', 'by', 'with', 'from', 'of',
                          'and', 'or', 'but', 'so', 'because', 'if', 'then', 'else',
                          'very', 'really', 'quite', 'just', 'only', 'also', 'too',
                          'this', 'that', 'these', 'those', 'there', 'here'}

            # 找出可以扩展的词汇（名词、动词、形容词）
            expandable_words = []

            for word in words:
                word_lower = word.lower()

                # 跳过停用词
                if word_lower in stop_words:
                    continue

                # 跳过过短的词
                if len(word_lower) < 3:
                    continue

                # 尝试获取上位词
                hypernyms = self.get_hypernyms(word_lower, levels=1)

                if hypernyms:
                    expanded = hypernyms[0]
                    if expanded.lower() != word_lower and len(expanded) > 2:
                        # 获取词性信息（用于显示）
                        pos_info = ""
                        try:
                            synsets = self.wn.synsets(word_lower)
                            if synsets:
                                pos_map = {'n': '名词', 'v': '动词', 'a': '形容词', 'r': '副词'}
                                pos_info = pos_map.get(synsets[0].pos(), '未知')
                        except:
                            pass

                        expandable_words.append({
                            'original': word,
                            'expanded': expanded,
                            'type': 'hypernym',
                            'pos': pos_info
                        })

            # 如果没找到可扩展的词汇，尝试使用内置的语义层级
            if not expandable_words:
                # 内置的一些常见扩展关系
                builtin_expansions = {
                    'teacher': 'educator',
                    'student': 'learner',
                    'school': 'institution',
                    'book': 'publication',
                    'class': 'lesson',
                    'learn': 'acquire',
                    'teach': 'instruct',
                    'study': 'research',
                    'read': 'peruse',
                    'write': 'compose',
                    'help': 'assist',
                    'work': 'operate',
                    'good': 'excellent',
                    'bad': 'poor',
                    'big': 'large',
                    'small': 'little',
                    'fast': 'quick',
                    'slow': 'unhurried'
                }

                for word in words:
                    word_lower = word.lower()
                    if word_lower in builtin_expansions:
                        expanded = builtin_expansions[word_lower]
                        expandable_words.append({
                            'original': word,
                            'expanded': expanded,
                            'type': 'builtin_hypernym',
                            'pos': '内置扩展'
                        })

            # 限制扩展数量
            expandable_words = expandable_words[:max_expansions]

            # 生成扩展句子
            for item in expandable_words:
                original = item['original']
                expanded = item['expanded']

                # 保持原词的大小写格式
                if original[0].isupper():
                    expanded = expanded[0].upper() + expanded[1:] if expanded else expanded

                # 替换单词（只替换第一次出现）
                new_sentence = sentence.replace(original, expanded, 1)

                expansions.append({
                    'text': new_sentence,
                    'original_word': original,
                    'expanded_word': expanded,
                    'type': item['type'],
                    'pos': item.get('pos', ''),
                    'direction': 'generalization',
                    'reason': f'语义扩大: "{original}" → "{expanded}" (基于{"WordNet" if item["type"] == "hypernym" else "内置词典"})'
                })

            return expansions

    def find_semantic_relation(self, word1: str, word2: str, pos: str = None) -> Optional[str]:
        """
        查找两个词之间的语义关系（基于WordNet）

        Returns:
            'synonym', 'hypernym', 'hyponym', 'meronym', 'holonym', 'antonym', or None
        """
        if not self.wordnet_available:
            return None

        word1_lower = word1.lower()
        word2_lower = word2.lower()

        # 检查同义
        synonyms = self.get_synonyms(word1_lower, pos)
        if word2_lower in [s.lower() for s in synonyms]:
            return 'synonym'

        # 检查反义
        antonyms = self.get_antonyms(word1_lower, pos)
        if word2_lower in [a.lower() for a in antonyms]:
            return 'antonym'

        # 检查上下位关系
        hyper_path = self.get_semantic_chain(word1_lower, max_depth=6, pos=pos)
        if word2_lower in [h.lower() for h in hyper_path]:
            idx = [h.lower() for h in hyper_path].index(word2_lower)
            if idx > 0:
                return 'hypernym'

        hyper_path2 = self.get_semantic_chain(word2_lower, max_depth=6, pos=pos)
        if word1_lower in [h.lower() for h in hyper_path2]:
            return 'hyponym'

        # 检查部分-整体关系
        meronyms = self.get_meronyms(word1_lower, pos)
        if word2_lower in [m.lower() for m in meronyms]:
            return 'meronym'

        holonyms = self.get_holonyms(word1_lower, pos)
        if word2_lower in [h.lower() for h in holonyms]:
            return 'holonym'

        return None


# 测试代码
if __name__ == '__main__':
    print("=" * 60)
    print("测试基于WordNet的同义词管理器")
    print("=" * 60)

    try:
        sm = SynonymManager()

        test_words = ['teacher', 'student', 'learn', 'good', 'fast']

        for word in test_words:
            print(f"\n{'=' * 40}")
            print(f"单词: {word}")
            print(f"{'=' * 40}")

            info = sm.get_word_info(word)

            print(f"同义词: {', '.join(info['synonyms'][:5])}")
            print(f"反义词: {', '.join(info['antonyms'])}")
            print(f"上位词: {', '.join(info['hypernyms'])}")
            print(f"下位词: {', '.join(info['hyponyms'][:3])}")
            print(f"语义链: {' → '.join(info['semantic_chain'])}")

            # 测试句子扩展
            sentence = "The teacher helps students learn."
            print(f"\n原始句子: {sentence}")
            expansions = sm.expand_sentence_hypernyms(sentence)
            for exp in expansions[:3]:
                print(f"  扩展: {exp['text']}")
                print(f"    原因: {exp['reason']}")

        print("\n✓ 所有测试完成")

    except Exception as e:
        print(f"✗ 初始化失败: {e}")
        print("请确保已安装 WordNet: python -m nltk.downloader wordnet")