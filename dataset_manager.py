# dataset_manager.py - 公开数据集管理器
import os
import json
import re
import requests
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, asdict
from collections import defaultdict
import time
import random

# 尝试导入 nltk
try:
    import nltk
    from nltk.corpus import wordnet as wn

    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False
    print("警告: nltk未安装，部分功能可能受限")


@dataclass
class WordEntry:
    """单词条目"""
    word: str
    pos: str  # 词性: noun, verb, adj, adv
    definition: str
    chinese_meaning: List[str]
    examples: List[str]
    synonyms: List[str]
    antonyms: List[str]
    hypernyms: List[str]  # 上位词
    hyponyms: List[str]  # 下位词
    meronyms: List[str]  # 部分词
    holonyms: List[str]  # 整体词
    frequency: int  # 词频等级 (1-5)
    difficulty: int  # 难度等级 (1-5)


class OxfordDictionaryAPI:
    """牛津词典API (公开免费版)"""

    def __init__(self):
        # 使用免费的牛津词典数据源
        # 注意：牛津官方API需要申请key，这里使用公开的替代数据源
        self.base_url = "https://api.dictionaryapi.dev/api/v2/entries/en"
        self.available = False
        self.cache = {}

        # 测试连接
        self._test_connection()

    def _test_connection(self):
        """测试API连接"""
        try:
            response = requests.get(f"{self.base_url}/hello", timeout=5)
            self.available = response.status_code == 200
            if self.available:
                print("✓ 牛津词典API (Free Dictionary API) 连接成功")
            else:
                print("⚠️ 牛津词典API连接失败，将使用本地数据")
        except:
            self.available = False
            print("⚠️ 牛津词典API不可用，将使用本地数据")

    def lookup(self, word: str) -> Optional[Dict]:
        """查询单词"""
        if not self.available:
            return None

        word_lower = word.lower()

        # 检查缓存
        if word_lower in self.cache:
            return self.cache[word_lower]

        try:
            response = requests.get(f"{self.base_url}/{word_lower}", timeout=5)
            if response.status_code == 200:
                data = response.json()
                if data and len(data) > 0:
                    self.cache[word_lower] = data[0]
                    return data[0]
        except Exception as e:
            pass

        return None

    def get_definitions(self, word: str) -> List[Dict]:
        """获取定义"""
        data = self.lookup(word)
        if not data:
            return []

        definitions = []
        for meaning in data.get('meanings', []):
            pos = meaning.get('partOfSpeech', '')
            for definition in meaning.get('definitions', [])[:3]:
                definitions.append({
                    'pos': pos,
                    'definition': definition.get('definition', ''),
                    'example': definition.get('example', '')
                })

        return definitions


class WordNetDataManager:
    """基于WordNet的数据管理器"""

    def __init__(self):
        self.wn = None
        self.wordnet_available = False
        self._init_wordnet()

    def _init_wordnet(self):
        """初始化WordNet"""
        if not NLTK_AVAILABLE:
            return

        try:
            # 确保WordNet已下载
            try:
                nltk.data.find('corpora/wordnet')
            except LookupError:
                nltk.download('wordnet', quiet=True)
                nltk.download('omw-1.4', quiet=True)

            from nltk.corpus import wordnet as wn
            self.wn = wn
            self.wordnet_available = True
            print("✓ WordNet 已加载")
        except Exception as e:
            print(f"⚠️ WordNet加载失败: {e}")

    def _get_pos_map(self, pos: str = None) -> List:
        """获取词性映射"""
        if not self.wordnet_available:
            return []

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
        """获取同义词"""
        if not self.wordnet_available:
            return []

        word_lower = word.lower()
        synonyms = set()

        try:
            pos_list = self._get_pos_map(pos)
            for wordnet_pos in pos_list:
                synsets = self.wn.synsets(word_lower, pos=wordnet_pos)
                for syn in synsets[:5]:
                    for lemma in syn.lemmas():
                        lemma_name = lemma.name().replace('_', ' ')
                        if lemma_name.lower() != word_lower:
                            synonyms.add(lemma_name)
        except Exception:
            pass

        return list(synonyms)[:limit]

    def get_antonyms(self, word: str, pos: str = None, limit: int = 5) -> List[str]:
        """获取反义词"""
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
        except Exception:
            pass

        return list(antonyms)[:limit]

    def get_hypernyms(self, word: str, pos: str = None, levels: int = 3) -> List[str]:
        """获取上位词（语义扩大）"""
        if not self.wordnet_available:
            return []

        word_lower = word.lower()
        hypernyms = []

        try:
            pos_list = self._get_pos_map(pos)
            for wordnet_pos in pos_list:
                synsets = self.wn.synsets(word_lower, pos=wordnet_pos)
                for syn in synsets[:3]:
                    for hyper in syn.hypernyms()[:levels]:
                        name = hyper.lemmas()[0].name().replace('_', ' ')
                        if name.lower() not in [h.lower() for h in hypernyms]:
                            hypernyms.append(name)
        except Exception:
            pass

        return hypernyms[:levels]

    def get_hyponyms(self, word: str, pos: str = None, limit: int = 5) -> List[str]:
        """获取下位词（语义缩小）"""
        if not self.wordnet_available:
            return []

        word_lower = word.lower()
        hyponyms = []

        try:
            pos_list = self._get_pos_map(pos)
            for wordnet_pos in pos_list:
                synsets = self.wn.synsets(word_lower, pos=wordnet_pos)
                for syn in synsets[:3]:
                    for hypo in syn.hyponyms()[:limit]:
                        name = hypo.lemmas()[0].name().replace('_', ' ')
                        if name.lower() not in [h.lower() for h in hyponyms]:
                            hyponyms.append(name)
        except Exception:
            pass

        return hyponyms[:limit]

    def get_meronyms(self, word: str, pos: str = None, limit: int = 5) -> List[str]:
        """获取部分词"""
        if not self.wordnet_available:
            return []

        word_lower = word.lower()
        meronyms = []

        try:
            pos_list = self._get_pos_map(pos)
            for wordnet_pos in pos_list:
                synsets = self.wn.synsets(word_lower, pos=wordnet_pos)
                for syn in synsets[:3]:
                    for part in syn.part_meronyms()[:limit]:
                        name = part.lemmas()[0].name().replace('_', ' ')
                        if name.lower() not in [h.lower() for h in meronyms]:
                            meronyms.append(name)
        except Exception:
            pass

        return meronyms[:limit]

    def get_holonyms(self, word: str, pos: str = None, limit: int = 5) -> List[str]:
        """获取整体词"""
        if not self.wordnet_available:
            return []

        word_lower = word.lower()
        holonyms = []

        try:
            pos_list = self._get_pos_map(pos)
            for wordnet_pos in pos_list:
                synsets = self.wn.synsets(word_lower, pos=wordnet_pos)
                for syn in synsets[:3]:
                    for whole in syn.part_holonyms()[:limit]:
                        name = whole.lemmas()[0].name().replace('_', ' ')
                        if name.lower() not in [h.lower() for h in holonyms]:
                            holonyms.append(name)
        except Exception:
            pass

        return holonyms[:limit]

    def get_semantic_chain(self, word: str, max_depth: int = 6, pos: str = None) -> List[str]:
        """获取语义链"""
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

    def get_definition(self, word: str, pos: str = None) -> List[Dict]:
        """获取定义"""
        if not self.wordnet_available:
            return []

        word_lower = word.lower()
        definitions = []

        try:
            pos_list = self._get_pos_map(pos)
            for wordnet_pos in pos_list:
                synsets = self.wn.synsets(word_lower, pos=wordnet_pos)
                for syn in synsets[:3]:
                    definitions.append({
                        'pos': self._pos_to_string(wordnet_pos),
                        'definition': syn.definition(),
                        'examples': syn.examples()[:2]
                    })
        except Exception:
            pass

        return definitions

    def _pos_to_string(self, pos) -> str:
        """将WordNet词性转换为字符串"""
        if not self.wordnet_available:
            return 'unknown'

        if pos == self.wn.NOUN:
            return 'noun'
        elif pos == self.wn.VERB:
            return 'verb'
        elif pos == self.wn.ADJ:
            return 'adjective'
        elif pos == self.wn.ADV:
            return 'adverb'
        return 'unknown'


class BuiltinDictionary:
    """内置词典（备用数据源）"""

    def __init__(self):
        self.dictionary = self._build_dictionary()

    def _build_dictionary(self) -> Dict[str, Dict]:
        """构建内置词典"""
        return {
            # 基础词汇
            'teacher': {
                'definitions': [{'pos': 'noun', 'definition': 'A person who teaches or instructs',
                                 'examples': ['She is a dedicated teacher.']}],
                'chinese': ['教师', '老师'],
                'synonyms': ['instructor', 'educator', 'professor', 'tutor', 'trainer'],
                'antonyms': ['student', 'pupil', 'learner'],
                'hypernyms': ['professional', 'educator', 'person'],
                'hyponyms': ['professor', 'instructor', 'tutor', 'mentor'],
                'frequency': 4,
                'difficulty': 1
            },
            'student': {
                'definitions': [{'pos': 'noun', 'definition': 'A person who is studying at a school or college',
                                 'examples': ['He is a diligent student.']}],
                'chinese': ['学生'],
                'synonyms': ['pupil', 'learner', 'scholar', 'apprentice'],
                'antonyms': ['teacher', 'instructor', 'professor'],
                'hypernyms': ['learner', 'person'],
                'hyponyms': ['undergraduate', 'graduate', 'freshman', 'senior'],
                'frequency': 5,
                'difficulty': 1
            },
            'learn': {
                'definitions': [{'pos': 'verb', 'definition': 'To gain knowledge or skill',
                                 'examples': ['I want to learn English.']}],
                'chinese': ['学习', '学会'],
                'synonyms': ['study', 'acquire', 'master', 'understand', 'grasp'],
                'antonyms': ['teach', 'instruct', 'ignore'],
                'hypernyms': ['acquire', 'gain'],
                'hyponyms': ['memorize', 'practice', 'research', 'explore'],
                'frequency': 5,
                'difficulty': 1
            },
            'teach': {
                'definitions': [{'pos': 'verb', 'definition': 'To impart knowledge or skill',
                                 'examples': ['She teaches mathematics.']}],
                'chinese': ['教', '教授'],
                'synonyms': ['instruct', 'educate', 'train', 'coach', 'guide'],
                'antonyms': ['learn', 'study', 'ignore'],
                'hypernyms': ['inform', 'educate'],
                'hyponyms': ['tutor', 'lecture', 'demonstrate', 'explain'],
                'frequency': 5,
                'difficulty': 1
            },
            'knowledge': {
                'definitions': [
                    {'pos': 'noun', 'definition': 'Facts, information, and skills acquired through experience',
                     'examples': ['Knowledge is power.']}],
                'chinese': ['知识', '学问'],
                'synonyms': ['understanding', 'wisdom', 'expertise', 'insight', 'awareness'],
                'antonyms': ['ignorance', 'inexperience'],
                'hypernyms': ['cognition', 'information'],
                'hyponyms': ['expertise', 'erudition', 'learning'],
                'frequency': 4,
                'difficulty': 2
            },
            'education': {
                'definitions': [
                    {'pos': 'noun', 'definition': 'The process of receiving or giving systematic instruction',
                     'examples': ['Education is important.']}],
                'chinese': ['教育'],
                'synonyms': ['instruction', 'schooling', 'training', 'learning'],
                'antonyms': ['ignorance'],
                'hypernyms': ['process', 'activity'],
                'hyponyms': ['elementary education', 'higher education', 'vocational education'],
                'frequency': 4,
                'difficulty': 2
            },
            'skill': {
                'definitions': [{'pos': 'noun', 'definition': 'The ability to do something well',
                                 'examples': ['He has great skill.']}],
                'chinese': ['技能', '技巧'],
                'synonyms': ['ability', 'expertise', 'competence', 'talent', 'proficiency'],
                'antonyms': ['incompetence', 'ineptitude'],
                'hypernyms': ['ability', 'competence'],
                'hyponyms': ['communication skill', 'technical skill', 'soft skill'],
                'frequency': 4,
                'difficulty': 2
            },
            'good': {
                'definitions': [{'pos': 'adjective', 'definition': 'To be desired or approved of',
                                 'examples': ['This is a good book.']}],
                'chinese': ['好的', '优秀的'],
                'synonyms': ['excellent', 'fine', 'superior', 'quality', 'great'],
                'antonyms': ['bad', 'poor', 'inferior'],
                'hypernyms': ['quality'],
                'hyponyms': ['excellent', 'wonderful', 'fantastic'],
                'frequency': 5,
                'difficulty': 1
            },
            'bad': {
                'definitions': [{'pos': 'adjective', 'definition': 'Of poor quality or a low standard',
                                 'examples': ['That was a bad idea.']}],
                'chinese': ['坏的', '糟糕的'],
                'synonyms': ['poor', 'inferior', 'terrible', 'awful', 'unpleasant'],
                'antonyms': ['good', 'excellent', 'great'],
                'hypernyms': ['quality'],
                'hyponyms': ['terrible', 'horrible', 'awful'],
                'frequency': 5,
                'difficulty': 1
            },
            'big': {
                'definitions': [
                    {'pos': 'adjective', 'definition': 'Of considerable size or extent', 'examples': ['a big house']}],
                'chinese': ['大的', '巨大的'],
                'synonyms': ['large', 'huge', 'enormous', 'gigantic', 'immense'],
                'antonyms': ['small', 'tiny', 'little'],
                'hypernyms': ['size'],
                'hyponyms': ['enormous', 'gigantic', 'colossal'],
                'frequency': 5,
                'difficulty': 1
            },
            'fast': {
                'definitions': [{'pos': 'adjective', 'definition': 'Moving or capable of moving at high speed',
                                 'examples': ['a fast car']}],
                'chinese': ['快的', '迅速的'],
                'synonyms': ['quick', 'speedy', 'rapid', 'swift', 'hasty'],
                'antonyms': ['slow', 'sluggish', 'leisurely'],
                'hypernyms': ['speed'],
                'hyponyms': ['express', 'accelerated', 'high-speed'],
                'frequency': 4,
                'difficulty': 1
            },
            'happy': {
                'definitions': [{'pos': 'adjective', 'definition': 'Feeling or showing pleasure or contentment',
                                 'examples': ['She looks happy.']}],
                'chinese': ['快乐的', '幸福的'],
                'synonyms': ['joyful', 'cheerful', 'delighted', 'pleased', 'content'],
                'antonyms': ['sad', 'unhappy', 'miserable'],
                'hypernyms': ['emotion'],
                'hyponyms': ['ecstatic', 'elated', 'joyful'],
                'frequency': 5,
                'difficulty': 1
            },
            'run': {
                'definitions': [{'pos': 'verb', 'definition': 'Move at a speed faster than a walk',
                                 'examples': ['He runs every morning.']}],
                'chinese': ['跑', '奔跑'],
                'synonyms': ['sprint', 'dash', 'jog', 'race', 'hurry'],
                'antonyms': ['walk', 'stroll', 'stand'],
                'hypernyms': ['move', 'travel'],
                'hyponyms': ['sprint', 'jog', 'dash', 'race'],
                'frequency': 5,
                'difficulty': 1
            },
            'work': {
                'definitions': [{'pos': 'verb', 'definition': 'Be engaged in physical or mental activity',
                                 'examples': ['She works hard.']}],
                'chinese': ['工作', '劳动'],
                'synonyms': ['labor', 'toil', 'operate', 'function', 'perform'],
                'antonyms': ['rest', 'relax', 'play'],
                'hypernyms': ['activity', 'action'],
                'hyponyms': ['collaborate', 'cooperate', 'volunteer'],
                'frequency': 5,
                'difficulty': 1
            }
        }

    def get(self, word: str) -> Optional[Dict]:
        """获取单词信息"""
        word_lower = word.lower()
        return self.dictionary.get(word_lower)


class PublicDatasetManager:
    """公开数据集管理器 - 整合多个数据源"""

    def __init__(self):
        self.wordnet = WordNetDataManager()
        self.oxford = OxfordDictionaryAPI()
        self.builtin = BuiltinDictionary()

        # 加载额外的公开数据集
        self._load_extra_datasets()

    def _load_extra_datasets(self):
        """加载额外的公开数据集"""
        # 基础词频数据 (来自CEFR词汇表)
        self.cefr_levels = self._load_cefr_levels()

        # 基础中文翻译
        self.chinese_translations = self._load_chinese_translations()

        print("✓ 公开数据集加载完成")

    def _load_cefr_levels(self) -> Dict[str, int]:
        """加载CEFR词频等级"""
        # A1=1, A2=2, B1=3, B2=4, C1=5
        return {
            'teacher': 2, 'student': 2, 'learn': 2, 'teach': 2,
            'knowledge': 3, 'education': 3, 'skill': 3, 'good': 2,
            'bad': 2, 'big': 2, 'small': 2, 'fast': 2, 'slow': 2,
            'happy': 2, 'sad': 2, 'run': 2, 'walk': 2, 'work': 2,
            'study': 2, 'read': 2, 'write': 2, 'speak': 2, 'listen': 2,
            'understand': 3, 'explain': 3, 'describe': 3, 'analyze': 4,
            'evaluate': 4, 'create': 4, 'innovate': 5, 'synthesize': 5
        }

    def _load_chinese_translations(self) -> Dict[str, List[str]]:
        """加载中文翻译数据"""
        return {
            'teacher': ['教师', '老师', '教员'],
            'student': ['学生', '学员', '学子'],
            'learn': ['学习', '学会', '获悉'],
            'teach': ['教', '教授', '教导'],
            'knowledge': ['知识', '学问', '学识'],
            'education': ['教育', '培养', '训练'],
            'skill': ['技能', '技巧', '本领'],
            'good': ['好的', '优秀的', '良好的'],
            'bad': ['坏的', '糟糕的', '差的'],
            'big': ['大的', '巨大的', '庞大的'],
            'small': ['小的', '微小的', '渺小的'],
            'fast': ['快的', '迅速的', '快速的'],
            'slow': ['慢的', '缓慢的', '迟缓的'],
            'happy': ['快乐的', '幸福的', '愉快的'],
            'sad': ['悲伤的', '难过的', '忧愁的'],
            'run': ['跑', '奔跑', '跑步'],
            'walk': ['走', '步行', '散步'],
            'work': ['工作', '劳动', '干活'],
            'study': ['学习', '研究', '攻读'],
            'read': ['读', '阅读', '朗读'],
            'write': ['写', '书写', '写作'],
            'speak': ['说', '讲话', '发言'],
            'listen': ['听', '倾听', '聆听'],
            'understand': ['理解', '明白', '懂得'],
            'explain': ['解释', '说明', '阐述'],
            'describe': ['描述', '描写', '形容'],
            'analyze': ['分析', '剖析', '解析'],
            'evaluate': ['评估', '评价', '评定'],
            'create': ['创造', '创作', '创建'],
            'innovate': ['创新', '革新', '改革'],
            'synthesize': ['综合', '合成', '整合']
        }

    def get_word_info(self, word: str, pos: str = None) -> Dict:
        """
        获取单词完整信息（整合所有数据源）

        Returns:
            包含单词完整信息的字典
        """
        word_lower = word.lower()

        # 初始化结果
        result = {
            'word': word,
            'definitions': [],
            'chinese_meanings': [],
            'synonyms': [],
            'antonyms': [],
            'hypernyms': [],
            'hyponyms': [],
            'meronyms': [],
            'holonyms': [],
            'semantic_chain': [],
            'frequency': 3,  # 默认中等频率
            'difficulty': 3,  # 默认中等难度
            'pos_detected': [],
            'source': []
        }

        # 1. 从WordNet获取语义关系
        if self.wordnet.wordnet_available:
            result['definitions'].extend(self.wordnet.get_definition(word_lower, pos))
            result['synonyms'] = self.wordnet.get_synonyms(word_lower, pos, limit=10)
            result['antonyms'] = self.wordnet.get_antonyms(word_lower, pos, limit=5)
            result['hypernyms'] = self.wordnet.get_hypernyms(word_lower, pos, levels=5)
            result['hyponyms'] = self.wordnet.get_hyponyms(word_lower, pos, limit=8)
            result['meronyms'] = self.wordnet.get_meronyms(word_lower, pos, limit=5)
            result['holonyms'] = self.wordnet.get_holonyms(word_lower, pos, limit=5)
            result['semantic_chain'] = self.wordnet.get_semantic_chain(word_lower, max_depth=6, pos=pos)
            result['source'].append('WordNet')

        # 2. 从牛津词典获取定义和例句
        oxford_data = self.oxford.lookup(word_lower)
        if oxford_data:
            for meaning in oxford_data.get('meanings', [])[:3]:
                for definition in meaning.get('definitions', [])[:2]:
                    result['definitions'].append({
                        'pos': meaning.get('partOfSpeech', ''),
                        'definition': definition.get('definition', ''),
                        'examples': [definition.get('example')] if definition.get('example') else []
                    })
            result['source'].append('Oxford Dictionary')

        # 3. 从内置词典获取数据（作为备用和补充）
        builtin_data = self.builtin.get(word_lower)
        if builtin_data:
            if not result['definitions']:
                result['definitions'] = builtin_data.get('definitions', [])
            if not result['synonyms']:
                result['synonyms'] = builtin_data.get('synonyms', [])
            if not result['antonyms']:
                result['antonyms'] = builtin_data.get('antonyms', [])
            if not result['hypernyms']:
                result['hypernyms'] = builtin_data.get('hypernyms', [])
            if not result['hyponyms']:
                result['hyponyms'] = builtin_data.get('hyponyms', [])
            result['source'].append('Built-in Dictionary')

        # 4. 添加中文翻译
        if word_lower in self.chinese_translations:
            result['chinese_meanings'] = self.chinese_translations[word_lower]
        elif builtin_data and 'chinese' in builtin_data:
            result['chinese_meanings'] = builtin_data.get('chinese', [])

        # 5. 添加词频和难度信息
        if word_lower in self.cefr_levels:
            level = self.cefr_levels[word_lower]
            result['frequency'] = level
            result['difficulty'] = level

        # 6. 检测词性
        if self.wordnet.wordnet_available and result['definitions']:
            pos_set = set()
            for def_item in result['definitions']:
                if 'pos' in def_item:
                    pos_set.add(def_item['pos'])
            result['pos_detected'] = list(pos_set)

        # 7. 去重和清理
        result['definitions'] = self._deduplicate_definitions(result['definitions'])
        result['synonyms'] = list(dict.fromkeys(result['synonyms']))[:10]
        result['antonyms'] = list(dict.fromkeys(result['antonyms']))[:5]
        result['hypernyms'] = list(dict.fromkeys(result['hypernyms']))[:5]
        result['hyponyms'] = list(dict.fromkeys(result['hyponyms']))[:8]
        result['meronyms'] = list(dict.fromkeys(result['meronyms']))[:5]
        result['holonyms'] = list(dict.fromkeys(result['holonyms']))[:5]

        # 8. 构建语义网络
        result['semantic_network'] = self._build_semantic_network(word_lower, result)

        return result

    def _deduplicate_definitions(self, definitions: List[Dict]) -> List[Dict]:
        """去重定义"""
        seen = set()
        unique = []
        for d in definitions:
            key = f"{d.get('pos', '')}_{d.get('definition', '')}"
            if key not in seen:
                seen.add(key)
                unique.append(d)
        return unique[:5]

    def _build_semantic_network(self, word: str, word_info: Dict) -> Dict:
        """构建语义网络"""
        return {
            'center': word,
            'hypernyms': word_info.get('hypernyms', [])[:3],
            'hyponyms': word_info.get('hyponyms', [])[:5],
            'synonyms': word_info.get('synonyms', [])[:5],
            'related': (word_info.get('meronyms', []) + word_info.get('holonyms', []))[:5]
        }

    def get_hypernyms(self, word: str, pos: str = None, levels: int = 3) -> List[str]:
        """获取上位词"""
        return self.wordnet.get_hypernyms(word, pos, levels)

    def get_hyponyms(self, word: str, pos: str = None, limit: int = 8) -> List[str]:
        """获取下位词"""
        return self.wordnet.get_hyponyms(word, pos, limit)

    def get_semantic_chain(self, word: str, max_depth: int = 6, pos: str = None) -> List[str]:
        """获取语义链"""
        return self.wordnet.get_semantic_chain(word, max_depth, pos)

    def search_words(self, prefix: str, limit: int = 10) -> List[str]:
        """搜索单词（前缀匹配）"""
        prefix_lower = prefix.lower()
        matches = []

        # 从内置词典中搜索
        for word in self.builtin.dictionary.keys():
            if word.startswith(prefix_lower):
                matches.append(word)

        # 从CEFR词汇表中搜索
        for word in self.cefr_levels.keys():
            if word.startswith(prefix_lower) and word not in matches:
                matches.append(word)

        # 从中文翻译中搜索
        for word in self.chinese_translations.keys():
            if word.startswith(prefix_lower) and word not in matches:
                matches.append(word)

        return sorted(matches)[:limit]

    def get_word_frequency(self, word: str) -> int:
        """获取词频等级 (1-5)"""
        word_lower = word.lower()
        if word_lower in self.cefr_levels:
            return self.cefr_levels[word_lower]
        return 3


# 全局实例
dataset_manager = PublicDatasetManager()


def get_word_info(word: str, pos: str = None) -> Dict:
    """公开API：获取单词信息"""
    return dataset_manager.get_word_info(word, pos)


def get_hypernyms(word: str, pos: str = None, levels: int = 3) -> List[str]:
    """公开API：获取上位词"""
    return dataset_manager.get_hypernyms(word, pos, levels)


def get_hyponyms(word: str, pos: str = None, limit: int = 8) -> List[str]:
    """公开API：获取下位词"""
    return dataset_manager.get_hyponyms(word, pos, limit)


def get_semantic_chain(word: str, max_depth: int = 6, pos: str = None) -> List[str]:
    """公开API：获取语义链"""
    return dataset_manager.get_semantic_chain(word, max_depth, pos)


def search_words(prefix: str, limit: int = 10) -> List[str]:
    """公开API：搜索单词"""
    return dataset_manager.search_words(prefix, limit)


# 测试代码
if __name__ == '__main__':
    print("=" * 60)
    print("公开数据集管理器测试")
    print("=" * 60)

    test_words = ['teacher', 'student', 'learn', 'knowledge', 'good']

    for word in test_words:
        print(f"\n{'=' * 40}")
        print(f"单词: {word}")
        print(f"{'=' * 40}")

        info = get_word_info(word)

        print(f"📖 定义: {info['definitions'][0].get('definition', '') if info['definitions'] else '无'}")
        print(f"🇨🇳 中文: {', '.join(info['chinese_meanings'])}")
        print(f"🔄 同义词: {', '.join(info['synonyms'][:5])}")
        print(f"⬆️ 上位词: {', '.join(info['hypernyms'])}")
        print(f"⬇️ 下位词: {', '.join(info['hyponyms'][:5])}")
        print(f"🔗 语义链: {' → '.join(info['semantic_chain'])}")
        print(f"📊 难度等级: {info['difficulty']}/5")
        print(f"📚 数据源: {', '.join(info['source'])}")

        # 测试搜索
        if word == 'teacher':
            print(f"\n🔍 搜索 'te' 开头的单词: {search_words('te', 10)}")

    print("\n✓ 测试完成")