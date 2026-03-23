# app.py - 基于WordNet的深度语义优化的英语学习系统
from flask import Flask, request, jsonify, render_template, session
from flask_cors import CORS
import re
import random
import json
import os
from datetime import datetime
from collections import defaultdict
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Tuple
import ssl
import secrets

ssl._create_default_https_context = ssl._create_unverified_context

app = Flask(__name__)
app.secret_key = secrets.token_hex(32)
CORS(app)

# 导入数据库模型
from models import init_db, get_db_connection, UserManager, VocabularyManager, RandomWordManager

# 导入公开数据集管理器
from dataset_manager import (
    PublicDatasetManager,
    get_word_info as dataset_get_word_info,
    get_hypernyms as dataset_get_hypernyms,
    get_hyponyms as dataset_get_hyponyms,
    get_semantic_chain as dataset_get_semantic_chain,
    search_words as dataset_search_words
)

# 初始化数据库
init_db()

# 创建公开数据集管理器实例
dataset_manager = PublicDatasetManager()


# ============ 数据类定义 ============

@dataclass
class SemanticFrame:
    """语义框架 - 表示句子的深层语义结构"""
    predicate: str
    agent: Optional[str]
    patient: Optional[str]
    instrument: Optional[str]
    location: Optional[str]
    time: Optional[str]
    manner: Optional[str]
    purpose: Optional[str]
    tense: str
    aspect: str
    polarity: bool
    modality: Optional[str]


@dataclass
class SyntacticPattern:
    """句法模式 - 确保语法正确性"""
    structure: str
    constraints: List[str]
    transformations: Dict[str, str]


# ============ WordNet数据管理器 ============

class WordNetDataManager:
    """基于公开数据集的数据管理器 - 整合WordNet和内置词典"""

    def __init__(self):
        self.dataset = dataset_manager
        self.synonym_manager = self
        self.wordnet_available = self.dataset.wordnet.wordnet_available

        # 初始化动词框架
        self.verb_frames = self._init_verb_frames()
        self.semantic_nouns = self._init_semantic_nouns()
        self.adjective_scales = self._init_adjective_scales()
        self.discourse_markers = self._init_discourse_markers()
        self.tense_system = self._init_tense_system()

        print(f"✓ 公开数据集管理器初始化完成")
        print(f"  - WordNet: {'可用' if self.wordnet_available else '不可用'}")
        print(f"  - 内置词典: 可用")
        print(f"  - 词频数据: 可用")

    def _init_verb_frames(self) -> Dict:
        """初始化动词框架"""
        return {
            'teach': {
                'frames': [
                    {'pattern': 'NP teach NP', 'args': ['agent', 'patient'],
                     'example': 'I teach students', 'transitive': True},
                    {'pattern': 'NP teach NP NP', 'args': ['agent', 'patient', 'theme'],
                     'example': 'I teach students English', 'ditransitive': True},
                    {'pattern': 'NP teach NP to NP', 'args': ['agent', 'theme', 'patient'],
                     'example': 'I teach English to students', 'prepositional': True}
                ],
                'aspect': 'activity',
                'tense_rules': {
                    'present': 'teach/teaches',
                    'past': 'taught',
                    'participle': 'teaching',
                    'perfect': 'taught'
                }
            },
            'learn': {
                'frames': [
                    {'pattern': 'NP learn NP', 'args': ['agent', 'theme'],
                     'example': 'Students learn English', 'transitive': True},
                    {'pattern': 'NP learn to VP', 'args': ['agent', 'action'],
                     'example': 'Students learn to read', 'infinitive': True},
                    {'pattern': 'NP learn about NP', 'args': ['agent', 'topic'],
                     'example': 'Students learn about history', 'prepositional': True}
                ],
                'aspect': 'achievement',
                'tense_rules': {
                    'present': 'learn/learns',
                    'past': 'learned/learnt',
                    'participle': 'learning',
                    'perfect': 'learned/learnt'
                }
            },
            'study': {
                'frames': [
                    {'pattern': 'NP study NP', 'args': ['agent', 'theme'],
                     'example': 'I study English', 'transitive': True},
                    {'pattern': 'NP study', 'args': ['agent'],
                     'example': 'I study every day', 'intransitive': True}
                ],
                'aspect': 'activity',
                'tense_rules': {
                    'present': 'study/studies',
                    'past': 'studied',
                    'participle': 'studying',
                    'perfect': 'studied'
                }
            },
            'read': {
                'frames': [
                    {'pattern': 'NP read NP', 'args': ['agent', 'patient'],
                     'example': 'I read books', 'transitive': True},
                    {'pattern': 'NP read', 'args': ['agent'],
                     'example': 'I read every morning', 'intransitive': True}
                ],
                'aspect': 'activity',
                'tense_rules': {
                    'present': 'read/reads',
                    'past': 'read',
                    'participle': 'reading',
                    'perfect': 'read'
                }
            },
            'write': {
                'frames': [
                    {'pattern': 'NP write NP', 'args': ['agent', 'patient'],
                     'example': 'I write essays', 'transitive': True},
                    {'pattern': 'NP write to NP', 'args': ['agent', 'recipient'],
                     'example': 'I write to my friend', 'prepositional': True}
                ],
                'aspect': 'creation',
                'tense_rules': {
                    'present': 'write/writes',
                    'past': 'wrote',
                    'participle': 'writing',
                    'perfect': 'written'
                }
            },
            'help': {
                'frames': [
                    {'pattern': 'NP help NP', 'args': ['agent', 'beneficiary'],
                     'example': 'Teachers help students', 'transitive': True},
                    {'pattern': 'NP help NP (to) VP', 'args': ['agent', 'beneficiary', 'action'],
                     'example': 'Teachers help students learn', 'complex': True}
                ],
                'aspect': 'activity',
                'tense_rules': {
                    'present': 'help/helps',
                    'past': 'helped',
                    'participle': 'helping',
                    'perfect': 'helped'
                }
            },
            'work': {
                'frames': [
                    {'pattern': 'NP work', 'args': ['agent'],
                     'example': 'I work hard', 'intransitive': True},
                    {'pattern': 'NP work on NP', 'args': ['agent', 'theme'],
                     'example': 'I work on my project', 'prepositional': True},
                    {'pattern': 'NP work as NP', 'args': ['agent', 'role'],
                     'example': 'I work as a teacher', 'copular': True}
                ],
                'aspect': 'activity',
                'tense_rules': {
                    'present': 'work/works',
                    'past': 'worked',
                    'participle': 'working',
                    'perfect': 'worked'
                }
            },
            'be': {
                'frames': [
                    {'pattern': 'NP be NP', 'args': ['subject', 'predicate'],
                     'example': 'I am a teacher', 'copular': True},
                    {'pattern': 'NP be ADJ', 'args': ['subject', 'property'],
                     'example': 'I am happy', 'adjectival': True},
                    {'pattern': 'NP be PREP NP', 'args': ['subject', 'location'],
                     'example': 'I am in the classroom', 'locative': True}
                ],
                'aspect': 'state',
                'tense_rules': {
                    'present': 'am/is/are',
                    'past': 'was/were',
                    'participle': 'being',
                    'perfect': 'been'
                }
            }
        }

    def _init_semantic_nouns(self) -> Dict:
        """初始化名词的语义分类"""
        return {
            'person_profession': {
                'teacher': {'attributes': ['educated', 'experienced', 'patient']},
                'student': {'attributes': ['young', 'curious', 'diligent']},
                'professor': {'attributes': ['knowledgeable', 'research-oriented']}
            },
            'education': {
                'school': {'attributes': ['educational', 'structured']},
                'class': {'attributes': ['educational', 'interactive']},
                'book': {'attributes': ['informative', 'educational']}
            },
            'cognition': {
                'knowledge': {'attributes': ['valuable', 'powerful']},
                'skill': {'attributes': ['learned', 'practiced']}
            }
        }

    def _init_adjective_scales(self) -> Dict:
        """初始化形容词的程度体系"""
        return {
            'good': {
                'positive': 'good',
                'comparative': 'better',
                'superlative': 'best',
                'intensifiers': ['very', 'extremely', 'remarkably'],
                'diminishers': ['quite', 'fairly', 'rather'],
                'antonym_scale': 'bad'
            },
            'bad': {
                'positive': 'bad',
                'comparative': 'worse',
                'superlative': 'worst',
                'intensifiers': ['very', 'extremely', 'terribly'],
                'antonym_scale': 'good'
            },
            'big': {
                'positive': 'big',
                'comparative': 'bigger',
                'superlative': 'biggest',
                'synonyms': ['large', 'huge', 'enormous', 'vast'],
                'antonym_scale': 'small'
            },
            'important': {
                'positive': 'important',
                'comparative': 'more important',
                'superlative': 'most important',
                'synonyms': ['significant', 'crucial', 'vital', 'essential']
            }
        }

    def _init_discourse_markers(self) -> Dict:
        """初始化话语标记"""
        return {
            'cause_effect': {
                'because': '前因后果',
                'since': '已知原因',
                'as': '明显原因',
                'due to': '归因于'
            },
            'contrast': {
                'although': '让步转折',
                'though': '口语让步',
                'even though': '强调让步',
                'while': '对比转折',
                'whereas': '正式对比'
            },
            'condition': {
                'if': '开放条件',
                'unless': '否定条件',
                'provided that': '正式条件',
                'as long as': '充分条件'
            },
            'purpose': {
                'so that': '目的',
                'in order to': '正式目的',
                'so as to': '避免目的'
            },
            'result': {
                'therefore': '正式结果',
                'thus': '学术结果',
                'as a result': '明确结果',
                'consequently': '逻辑结果'
            }
        }

    def _init_tense_system(self) -> Dict:
        """初始化时态系统"""
        return {
            'present_simple': {
                'form': 'V/V-s',
                'usage': '习惯、事实、永恒真理',
                'signal_words': ['always', 'usually', 'often', 'sometimes', 'never', 'every day'],
                'be_form': {1: 'am', 2: 'are', 3: 'is', 'plural': 'are'}
            },
            'present_continuous': {
                'form': 'am/is/are + V-ing',
                'usage': '正在进行、暂时情况、计划未来',
                'signal_words': ['now', 'at the moment', 'currently', 'these days']
            },
            'past_simple': {
                'form': 'V-ed (regular) / irregular',
                'usage': '完成的过去动作',
                'signal_words': ['yesterday', 'last week', 'ago', 'in 2020'],
                'be_form': {1: 'was', 2: 'were', 3: 'was', 'plural': 'were'}
            },
            'present_perfect': {
                'form': 'have/has + V3',
                'usage': '过去与现在的联系、经验、未完成',
                'signal_words': ['ever', 'never', 'already', 'yet', 'since', 'for'],
                'be_form': 'have/has been'
            },
            'future_will': {
                'form': 'will + V',
                'usage': '预测、承诺、即时决定',
                'signal_words': ['tomorrow', 'next week', 'soon', 'in the future']
            },
            'future_be_going_to': {
                'form': 'am/is/are going to + V',
                'usage': '计划、意图、即将发生',
                'signal_words': ['plan to', 'intend to', 'about to']
            }
        }

    def get_word_info(self, word: str, pos: str = None) -> Dict:
        """获取单词信息 - 使用公开数据集"""
        return self.dataset.get_word_info(word, pos)

    def get_hypernyms(self, word: str, pos: str = None, levels: int = 3) -> List[str]:
        """获取上位词"""
        return self.dataset.get_hypernyms(word, pos, levels)

    def get_hyponyms(self, word: str, pos: str = None, limit: int = 5) -> List[str]:
        """获取下位词"""
        return self.dataset.get_hyponyms(word, pos, limit)

    def get_semantic_chain(self, word: str, max_depth: int = 6, pos: str = None) -> List[str]:
        """获取语义链"""
        return self.dataset.get_semantic_chain(word, max_depth, pos)

    def get_synonyms(self, word: str, pos: str = None, limit: int = 10) -> List[str]:
        """获取同义词"""
        info = self.get_word_info(word, pos)
        return info.get('synonyms', [])[:limit]

    def get_antonyms(self, word: str, pos: str = None, limit: int = 5) -> List[str]:
        """获取反义词"""
        info = self.get_word_info(word, pos)
        return info.get('antonyms', [])[:limit]

    def get_meronyms(self, word: str, pos: str = None, limit: int = 5) -> List[str]:
        """获取部分词"""
        info = self.get_word_info(word, pos)
        return info.get('meronyms', [])[:limit]

    def get_holonyms(self, word: str, pos: str = None, limit: int = 5) -> List[str]:
        """获取整体词"""
        info = self.get_word_info(word, pos)
        return info.get('holonyms', [])[:limit]

    def get_all_semantic_relations(self, word: str, pos: str = None) -> Dict:
        """获取所有语义关系"""
        return self.get_word_info(word, pos)

    def get_verb_frame(self, verb: str) -> Optional[Dict]:
        """获取动词框架"""
        return self.verb_frames.get(verb.lower())

    def get_noun_semantics(self, noun: str) -> Optional[Dict]:
        """获取名词语义信息"""
        for category, nouns in self.semantic_nouns.items():
            if noun.lower() in nouns:
                return nouns[noun.lower()]
        return None

    def get_tense_form(self, verb: str, tense: str, person: int = 3, number: str = 'singular') -> str:
        """获取正确的时态形式"""
        frame = self.get_verb_frame(verb)
        if not frame:
            if tense == 'present':
                return verb if (person == 1 and number == 'singular') else verb + 's'
            return verb

        rules = frame.get('tense_rules', {})
        form = rules.get(tense, verb)

        if '/' in form:
            forms = form.split('/')
            if tense == 'present':
                if len(forms) == 3:
                    return forms[0] if person == 1 else forms[1] if number == 'singular' else forms[2]
                else:
                    return forms[0] if (person == 1 and number == 'singular') else forms[1]
            else:
                return forms[0]

        return form


# ============ 深度语义分析器 ============

class DeepSemanticAnalyzer:
    """深度语义分析器"""

    def __init__(self, data_manager: WordNetDataManager):
        self.dm = data_manager
        self.semantic_roles = {
            'agent': ['I', 'you', 'we', 'they', 'he', 'she', 'teacher', 'student', 'professor'],
            'patient': ['student', 'book', 'class', 'lesson', 'English', 'math', 'knowledge'],
            'instrument': ['book', 'computer', 'pen', 'method', 'technique'],
            'beneficiary': ['student', 'child', 'people', 'society'],
            'experiencer': ['I', 'you', 'he', 'she', 'student', 'teacher']
        }
        self.tense_markers = {
            'present_simple': ['every day', 'always', 'usually', 'often', 'sometimes'],
            'present_continuous': ['now', 'at the moment', 'currently', 'look', 'listen'],
            'past_simple': ['yesterday', 'last', 'ago', 'in 2019'],
            'present_perfect': ['ever', 'never', 'already', 'yet', 'since', 'for'],
            'future': ['tomorrow', 'next', 'soon', 'will', 'going to']
        }
        self.aspect_markers = {
            'activity': ['-ing', 'continuously', 'keep'],
            'achievement': ['manage to', 'succeed in', 'finally'],
            'accomplishment': ['finish', 'complete', 'build'],
            'state': ['know', 'believe', 'love', 'have']
        }

    def parse(self, sentence: str) -> Dict:
        """深度解析句子"""
        tokens = self._tokenize(sentence)
        pos_tags = self._pos_tag(tokens)

        subject = self._extract_subject(tokens, pos_tags)
        verb = self._extract_main_verb(tokens, pos_tags)
        obj = self._extract_object(tokens, pos_tags)

        frame = self._build_semantic_frame(sentence, tokens, pos_tags, subject, verb, obj)
        tense, aspect = self._identify_tense_aspect(sentence, verb, pos_tags)
        modifiers = self._extract_modifiers(sentence, tokens, pos_tags)

        return {
            'text': sentence,
            'tokens': tokens,
            'pos_tags': pos_tags,
            'constituents': {
                'subject': subject,
                'verb': verb,
                'object': obj,
                'indirect_object': self._extract_indirect_object(tokens, pos_tags)
            },
            'semantic_frame': asdict(frame),
            'tense': tense,
            'aspect': aspect,
            'modifiers': modifiers,
            'complexity': self._calculate_complexity(tokens, pos_tags, modifiers),
            'voice': 'passive' if 'be' in tokens and any(p.startswith('VBN') for _, p in pos_tags) else 'active'
        }

    def _tokenize(self, sentence: str) -> List[str]:
        """分词"""
        return re.findall(r'\b\w+\b|[^\w\s]', sentence)

    def _pos_tag(self, tokens: List[str]) -> List[Tuple[str, str]]:
        """词性标注"""
        tags = []
        for i, token in enumerate(tokens):
            tag = self._guess_pos(token, i, tokens)
            tags.append((token, tag))
        return tags

    def _guess_pos(self, token: str, position: int, context: List[str]) -> str:
        """推测词性"""
        token_lower = token.lower()

        if token_lower in ['am', 'is', 'are', 'was', 'were', 'be', 'been', 'being']:
            return 'VB'
        if token_lower in ['have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'can', 'could']:
            return 'MD'

        if token_lower in self.dm.verb_frames:
            if position > 0 and context[position - 1].lower() in ['to']:
                return 'VB'
            if position > 0 and context[position - 1].lower() in ['am', 'is', 'are', 'was', 'were']:
                return 'VBG'
            if position > 0 and context[position - 1].lower() in ['have', 'has', 'had']:
                return 'VBN'
            return 'VB'

        if token[0].isupper() and position > 0:
            return 'NNP'
        if token.endswith('tion') or token.endswith('ment') or token.endswith('ness'):
            return 'NN'
        if token.endswith('ful') or token.endswith('ous') or token.endswith('ive'):
            return 'JJ'
        if token.endswith('ly'):
            return 'RB'
        if token_lower in ['in', 'on', 'at', 'to', 'for', 'with', 'by', 'from']:
            return 'IN'
        if token_lower in ['a', 'an', 'the']:
            return 'DT'
        if token_lower in ['I', 'you', 'he', 'she', 'it', 'we', 'they']:
            return 'PRP'

        return 'NN'

    def _extract_subject(self, tokens: List[str], pos_tags: List[Tuple[str, str]]) -> Optional[Dict]:
        """提取主语"""
        for i, (token, tag) in enumerate(pos_tags):
            if tag in ['NN', 'NNP', 'PRP', 'NNS']:
                if i > 0 and pos_tags[i - 1][1] == 'IN':
                    continue
                return {
                    'text': token,
                    'type': 'pronoun' if tag == 'PRP' else 'noun',
                    'position': i,
                    'semantic_role': 'agent' if token.lower() in self.semantic_roles['agent'] else 'experiencer'
                }
        return None

    def _extract_main_verb(self, tokens: List[str], pos_tags: List[Tuple[str, str]]) -> Optional[Dict]:
        """提取主要动词"""
        for i, (token, tag) in enumerate(pos_tags):
            if tag in ['VB', 'VBD', 'VBG', 'VBN', 'VBP', 'VBZ']:
                frame = self.dm.get_verb_frame(token.lower())
                return {
                    'text': token,
                    'lemma': token.lower(),
                    'tag': tag,
                    'frame': frame,
                    'position': i,
                    'auxiliaries': self._extract_auxiliaries(tokens, pos_tags, i)
                }
        return None

    def _extract_auxiliaries(self, tokens: List[str], pos_tags: List[Tuple[str, str]], verb_pos: int) -> List[str]:
        """提取助动词"""
        auxiliaries = []
        for i in range(max(0, verb_pos - 3), verb_pos):
            if pos_tags[i][1] in ['MD', 'VB', 'VBP', 'VBZ', 'VBD'] and tokens[i].lower() in [
                'will', 'would', 'can', 'could', 'may', 'might', 'must', 'shall', 'should',
                'have', 'has', 'had', 'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
                'do', 'does', 'did'
            ]:
                auxiliaries.append(tokens[i])
        return auxiliaries

    def _extract_object(self, tokens: List[str], pos_tags: List[Tuple[str, str]]) -> Optional[Dict]:
        """提取宾语"""
        verb_found = False
        for i, (token, tag) in enumerate(pos_tags):
            if tag in ['VB', 'VBD', 'VBG', 'VBN', 'VBP', 'VBZ']:
                verb_found = True
                continue
            if verb_found and tag in ['NN', 'NNP', 'NNS', 'PRP']:
                if i + 1 < len(tokens) and tokens[i + 1].lower() in ['to', 'for']:
                    continue
                return {
                    'text': token,
                    'type': 'direct_object',
                    'position': i
                }
        return None

    def _extract_indirect_object(self, tokens: List[str], pos_tags: List[Tuple[str, str]]) -> Optional[Dict]:
        """提取间接宾语"""
        for i, token in enumerate(tokens):
            if token.lower() in ['to', 'for'] and i + 1 < len(tokens):
                if pos_tags[i + 1][1] in ['NN', 'NNP', 'PRP']:
                    return {
                        'text': tokens[i + 1],
                        'preposition': token,
                        'type': 'indirect_object',
                        'position': i + 1
                    }
        return None

    def _build_semantic_frame(self, sentence: str, tokens: List[str],
                              pos_tags: List[Tuple[str, str]],
                              subject: Optional[Dict],
                              verb: Optional[Dict],
                              obj: Optional[Dict]) -> SemanticFrame:
        """构建语义框架"""
        aspect = 'state'
        if verb:
            frame = verb.get('frame')
            if frame:
                aspect = frame.get('aspect', 'state')

        return SemanticFrame(
            predicate=verb['lemma'] if verb else 'unknown',
            agent=subject['text'] if subject and subject.get('semantic_role') == 'agent' else None,
            patient=obj['text'] if obj else None,
            instrument=self._extract_instrument(sentence),
            location=self._extract_location(sentence),
            time=self._extract_time(sentence),
            manner=self._extract_manner(sentence),
            purpose=self._extract_purpose(sentence),
            tense='present',
            aspect=aspect,
            polarity='not' not in [t.lower() for t in tokens],
            modality=self._extract_modality(tokens)
        )

    def _extract_instrument(self, sentence: str) -> Optional[str]:
        match = re.search(r'with\s+(a|an|the)?\s*(\w+)', sentence, re.IGNORECASE)
        if match:
            instrument = match.group(2)
            if instrument in self.semantic_roles['instrument']:
                return instrument
        return None

    def _extract_location(self, sentence: str) -> Optional[str]:
        patterns = [
            r'in\s+(the|a|an)?\s*(classroom|school|university|library|room)',
            r'at\s+(the|a|an)?\s*(school|university|home|office)',
            r'on\s+(the|a)?\s*(campus|internet|web)'
        ]
        for pattern in patterns:
            match = re.search(pattern, sentence, re.IGNORECASE)
            if match:
                return match.group(2)
        return None

    def _extract_time(self, sentence: str) -> Optional[str]:
        patterns = [
            r'(every\s+\w+)',
            r'(today|tomorrow|yesterday)',
            r'(in\s+the\s+(morning|afternoon|evening))',
            r'(at\s+\d+\s*(am|pm)?)',
            r'(now|currently|lately)'
        ]
        for pattern in patterns:
            match = re.search(pattern, sentence, re.IGNORECASE)
            if match:
                return match.group(1)
        return None

    def _extract_manner(self, sentence: str) -> Optional[str]:
        patterns = [
            r'(carefully|quickly|slowly|diligently|enthusiastically)',
            r'(with|in)\s+(a|an|great|much)\s+(\w+)',
            r'by\s+(\w+ing)'
        ]
        for pattern in patterns:
            match = re.search(pattern, sentence, re.IGNORECASE)
            if match:
                return match.group(1)
        return None

    def _extract_purpose(self, sentence: str) -> Optional[str]:
        patterns = [
            r'to\s+(\w+)\s+(?:in order)?\s*(?:to|for)\s+(.+?)(?:\.|$)',
            r'so\s+that\s+(.+?)(?:\.|$)',
            r'in\s+order\s+to\s+(.+?)(?:\.|$)',
            r'for\s+the\s+purpose\s+of\s+(.+?)(?:\.|$)'
        ]
        for pattern in patterns:
            match = re.search(pattern, sentence, re.IGNORECASE)
            if match:
                return match.group(1)
        return None

    def _extract_modality(self, tokens: List[str]) -> Optional[str]:
        modals = ['can', 'could', 'may', 'might', 'must', 'should', 'will', 'would']
        for token in tokens:
            if token.lower() in modals:
                return token.lower()
        return None

    def _identify_tense_aspect(self, sentence: str, verb: Optional[Dict],
                               pos_tags: List[Tuple[str, str]]) -> Tuple[str, str]:
        """识别时态和体貌"""
        sentence_lower = sentence.lower()

        if verb and any(aux in ['am', 'is', 'are', 'was', 'were'] for aux in verb.get('auxiliaries', [])):
            if verb.get('tag') == 'VBG':
                if any(aux in ['was', 'were'] for aux in verb.get('auxiliaries', [])):
                    return 'past_continuous', 'activity'
                return 'present_continuous', 'activity'

        if verb and any(aux in ['have', 'has', 'had'] for aux in verb.get('auxiliaries', [])):
            if verb.get('tag') == 'VBN':
                if 'had' in verb.get('auxiliaries', []):
                    return 'past_perfect', 'accomplishment'
                return 'present_perfect', 'accomplishment'

        if verb and 'will' in verb.get('auxiliaries', []):
            return 'future_simple', 'prospective'
        if 'going to' in sentence_lower:
            return 'future_be_going_to', 'intention'

        if verb and verb.get('tag') == 'VBD':
            return 'past_simple', 'perfective'

        return 'present_simple', 'habitual'

    def _extract_modifiers(self, sentence: str, tokens: List[str],
                           pos_tags: List[Tuple[str, str]]) -> Dict:
        """提取修饰成分"""
        return {
            'adjectives': [t for t, p in pos_tags if p == 'JJ'],
            'adverbs': [t for t, p in pos_tags if p == 'RB'],
            'prepositional_phrases': self._extract_pp(sentence),
            'subordinate_clauses': self._extract_subordinate_clauses(sentence)
        }

    def _extract_pp(self, sentence: str) -> List[str]:
        pattern = r'\b(in|on|at|to|for|with|by|from|of)\s+(the|a|an)?\s*(\w+(?:\s+\w+){0,2})'
        matches = re.findall(pattern, sentence, re.IGNORECASE)
        return [f"{m[0]} {m[2]}" for m in matches]

    def _extract_subordinate_clauses(self, sentence: str) -> List[str]:
        markers = ['that', 'which', 'who', 'when', 'where', 'why', 'how',
                   'although', 'because', 'since', 'if', 'unless', 'while']
        clauses = []
        for marker in markers:
            pattern = rf'\b{marker}\b.+?(?=[,;.]|\Z)'
            matches = re.findall(pattern, sentence, re.IGNORECASE)
            clauses.extend(matches)
        return clauses

    def _calculate_complexity(self, tokens: List[str], pos_tags: List[Tuple[str, str]],
                              modifiers: Dict) -> int:
        """计算复杂度"""
        score = 1
        word_count = len([t for t in tokens if t.isalpha()])
        if word_count > 20:
            score += 3
        elif word_count > 12:
            score += 2
        elif word_count > 8:
            score += 1

        clause_count = len(modifiers.get('subordinate_clauses', []))
        score += min(clause_count * 2, 4)
        pp_count = len(modifiers.get('prepositional_phrases', []))
        score += min(pp_count, 2)
        unique_pos = len(set(p for _, p in pos_tags))
        if unique_pos > 6:
            score += 1

        return min(10, score)


# ============ 语法正确的句子生成器 ============

class GrammaticalSentenceGenerator:
    """语法正确的句子生成器"""

    def __init__(self, data_manager: WordNetDataManager):
        self.dm = data_manager

    def generate_variations(self, parse_result: Dict, depth: int = 2) -> List[Dict]:
        """生成语法正确的句子变体"""
        variations = []

        lexical_vars = self._lexical_substitution(parse_result)
        variations.extend(lexical_vars)

        tense_vars = self._tense_transformation(parse_result)
        variations.extend(tense_vars)

        voice_vars = self._voice_transformation(parse_result)
        variations.extend(voice_vars)

        mood_vars = self._mood_transformation(parse_result)
        variations.extend(mood_vars)

        if depth > 1:
            complex_vars = self._complex_sentence_expansion(parse_result)
            variations.extend(complex_vars)
            enriched_vars = self._semantic_enrichment(parse_result)
            variations.extend(enriched_vars)

        seen = set()
        unique_vars = []
        for var in variations:
            text = var['text']
            if text not in seen and self._validate_sentence(text):
                seen.add(text)
                unique_vars.append(var)

        unique_vars.sort(key=lambda x: x.get('complexity', 1))
        return unique_vars

    def _lexical_substitution(self, parse_result: Dict) -> List[Dict]:
        """词汇替换"""
        variations = []
        constituents = parse_result.get('constituents', {})
        subject = constituents.get('subject', {})
        verb = constituents.get('verb', {})
        obj = constituents.get('object', {})

        if verb and verb.get('lemma'):
            lemma = verb['lemma']
            synonyms = self.dm.get_synonyms(lemma, pos='verb', limit=3)
            for syn in synonyms:
                new_sentence = self._reconstruct_sentence(parse_result, verb=syn)
                if new_sentence and self._validate_sentence(new_sentence):
                    variations.append({
                        'text': new_sentence,
                        'type': 'lexical',
                        'subtype': 'verb_synonym',
                        'reason': f'同义词替换: "{lemma}" → "{syn}" (WordNet)',
                        'complexity': parse_result.get('complexity', 1)
                    })

            hypernym = self.dm.get_hypernyms(lemma, pos='verb', levels=1)
            if hypernym and hypernym[0] != lemma:
                new_sentence = self._reconstruct_sentence(parse_result, verb=hypernym[0])
                if new_sentence and self._validate_sentence(new_sentence):
                    variations.append({
                        'text': new_sentence,
                        'type': 'semantic_expansion',
                        'subtype': 'verb_hypernym',
                        'reason': f'语义扩大: "{lemma}" → "{hypernym[0]}" (基于WordNet)',
                        'complexity': parse_result.get('complexity', 1) + 1
                    })

        if obj and obj.get('text'):
            obj_text = obj['text']
            synonyms = self.dm.get_synonyms(obj_text, pos='noun', limit=2)
            for syn in synonyms:
                new_sentence = self._reconstruct_sentence(parse_result, object_noun=syn)
                if new_sentence and self._validate_sentence(new_sentence):
                    variations.append({
                        'text': new_sentence,
                        'type': 'lexical',
                        'subtype': 'noun_synonym',
                        'reason': f'同义词替换: "{obj_text}" → "{syn}" (WordNet)',
                        'complexity': parse_result.get('complexity', 1)
                    })

            hypernym = self.dm.get_hypernyms(obj_text, pos='noun', levels=1)
            if hypernym and hypernym[0] != obj_text:
                new_sentence = self._reconstruct_sentence(parse_result, object_noun=hypernym[0])
                if new_sentence and self._validate_sentence(new_sentence):
                    variations.append({
                        'text': new_sentence,
                        'type': 'semantic_expansion',
                        'subtype': 'noun_hypernym',
                        'reason': f'语义扩大: "{obj_text}" → "{hypernym[0]}" (基于WordNet)',
                        'complexity': parse_result.get('complexity', 1) + 1
                    })

        if subject and subject.get('text'):
            subj_text = subject['text']
            hypernym = self.dm.get_hypernyms(subj_text, pos='noun', levels=1)
            if hypernym and hypernym[0] != subj_text:
                new_sentence = self._reconstruct_sentence(parse_result, subject=hypernym[0])
                if new_sentence and self._validate_sentence(new_sentence):
                    variations.append({
                        'text': new_sentence,
                        'type': 'semantic_expansion',
                        'subtype': 'subject_hypernym',
                        'reason': f'语义扩大: "{subj_text}" → "{hypernym[0]}" (基于WordNet)',
                        'complexity': parse_result.get('complexity', 1) + 1
                    })

        return variations

    def _tense_transformation(self, parse_result: Dict) -> List[Dict]:
        """时态变换"""
        variations = []
        constituents = parse_result.get('constituents', {})
        verb = constituents.get('verb', {})
        current_tense = parse_result.get('tense', 'present_simple')

        if not verb:
            return variations

        lemma = verb.get('lemma', '')
        if not lemma:
            return variations

        subject = constituents.get('subject', {})
        person = 3
        number = 'singular'
        if subject:
            if subject.get('text', '').lower() in ['I']:
                person, number = 1, 'singular'
            elif subject.get('text', '').lower() in ['we', 'they']:
                number = 'plural'

        if current_tense == 'present_simple':
            past_form = self.dm.get_tense_form(lemma, 'past', person, number)
            new_sentence = self._reconstruct_sentence(parse_result, verb=past_form, remove_aux=True)
            if new_sentence:
                variations.append({
                    'text': new_sentence,
                    'type': 'tense',
                    'subtype': 'past_simple',
                    'reason': '过去时态',
                    'complexity': parse_result.get('complexity', 1) + 1
                })

        future_form = self.dm.get_tense_form(lemma, 'present', person, number)
        new_sentence = self._reconstruct_sentence(parse_result, aux=['will'], verb=lemma)
        if new_sentence:
            variations.append({
                'text': new_sentence,
                'type': 'tense',
                'subtype': 'future_simple',
                'reason': '将来时态',
                'complexity': parse_result.get('complexity', 1) + 1
            })

        frame = verb.get('frame')
        aspect = frame.get('aspect') if frame else None
        if aspect == 'activity':
            participle = self.dm.get_tense_form(lemma, 'participle', person, number)
            aux = ['am'] if person == 1 and number == 'singular' else ['is'] if number == 'singular' else ['are']
            new_sentence = self._reconstruct_sentence(parse_result, aux=aux, verb=participle)
            if new_sentence:
                variations.append({
                    'text': new_sentence,
                    'type': 'tense',
                    'subtype': 'present_continuous',
                    'reason': '进行时态',
                    'complexity': parse_result.get('complexity', 1) + 1
                })

        return variations

    def _voice_transformation(self, parse_result: Dict) -> List[Dict]:
        """语态变换"""
        variations = []
        constituents = parse_result.get('constituents', {})
        verb = constituents.get('verb', {})
        obj = constituents.get('object', {})
        subject = constituents.get('subject', {})

        if not verb or not obj:
            return variations

        lemma = verb.get('lemma', '')
        if not lemma:
            return variations

        participle = self.dm.get_tense_form(lemma, 'perfect', 3, 'singular')
        tense = parse_result.get('tense', 'present_simple')
        obj_text = obj.get('text', '') if obj else ''

        if 'past' in tense:
            be = 'was' if obj_text.lower() in ['i', 'he', 'she', 'it'] else 'were'
        elif 'future' in tense:
            be = 'will be'
        else:
            be = 'is' if obj_text.lower() in ['he', 'she', 'it'] else 'are'

        subject_text = subject.get('text', '') if subject else ''
        agent_phrase = f' by {subject_text}' if subject_text else ''
        new_sentence = f'{obj_text.capitalize()} {be} {participle}{agent_phrase}.'

        variations.append({
            'text': new_sentence,
            'type': 'voice',
            'subtype': 'passive',
            'reason': '被动语态',
            'complexity': parse_result.get('complexity', 1) + 2
        })

        return variations

    def _mood_transformation(self, parse_result: Dict) -> List[Dict]:
        """语气变换"""
        variations = []
        constituents = parse_result.get('constituents', {})
        subject = constituents.get('subject', {})
        verb = constituents.get('verb', {})

        if not subject or not verb:
            return variations

        auxiliaries = verb.get('auxiliaries', [])
        main_verb = verb.get('text', '')
        subject_text = subject.get('text', '')

        if not main_verb:
            return variations

        if auxiliaries:
            aux = auxiliaries[0]
            rest = parse_result['text'].replace(subject_text, '').replace(main_verb, '').strip()
            rest = rest.replace(aux, '').strip(' .,')
            new_sentence = f'{aux.capitalize()} {subject_text} {main_verb} {rest}?'
        else:
            tense = parse_result.get('tense', 'present_simple')
            if 'past' in tense:
                do_form = 'Did'
                main_verb = verb.get('lemma', main_verb)
            else:
                do_form = 'Do' if subject_text.lower() in ['i', 'you', 'we', 'they'] else 'Does'
            rest = parse_result['text'].replace(subject_text, '').replace(verb.get('text', ''), '').strip(' .,')
            new_sentence = f'{do_form} {subject_text} {main_verb} {rest}?'

        variations.append({
            'text': new_sentence,
            'type': 'mood',
            'subtype': 'yes_no_question',
            'reason': '一般疑问句',
            'complexity': parse_result.get('complexity', 1)
        })

        if auxiliaries:
            aux = auxiliaries[-1]
            neg_aux = aux + ' not' if aux not in ['am', 'is', 'are', 'was', 'were'] else aux.replace('am', 'am not').replace('is', 'is not').replace('are', 'are not')
            rest = parse_result['text'].replace(aux, '').strip(' .,')
            new_sentence = f'{subject_text.capitalize()} {neg_aux} {rest}.'
        else:
            tense = parse_result.get('tense', 'present_simple')
            if 'past' in tense:
                neg = 'did not'
                main_verb = verb.get('lemma', main_verb)
            else:
                neg = 'do not' if subject_text.lower() in ['i', 'you', 'we', 'they'] else 'does not'
            rest = parse_result['text'].replace(subject_text, '').replace(verb.get('text', ''), '').strip(' .,')
            new_sentence = f'{subject_text.capitalize()} {neg} {main_verb} {rest}.'

        variations.append({
            'text': new_sentence,
            'type': 'mood',
            'subtype': 'negative',
            'reason': '否定句',
            'complexity': parse_result.get('complexity', 1)
        })

        obj = constituents.get('object', {})
        if obj and obj.get('text'):
            obj_text = obj.get('text', '')
            wh_word = 'What' if obj_text.lower() not in ['person', 'people', 'teacher', 'student'] else 'Who'

            if auxiliaries:
                aux = auxiliaries[0]
                rest = parse_result['text'].replace(subject_text, '').replace(obj_text, '').replace(main_verb, '').replace(aux, '').strip(' .,')
                new_sentence = f'{wh_word} {aux} {subject_text} {main_verb} {rest}?'
            else:
                tense = parse_result.get('tense', 'present_simple')
                if 'past' in tense:
                    do_form = 'did'
                    main_verb = verb.get('lemma', main_verb)
                else:
                    do_form = 'do' if subject_text.lower() in ['i', 'you', 'we', 'they'] else 'does'
                rest = parse_result['text'].replace(subject_text, '').replace(obj_text, '').replace(verb.get('text', ''), '').strip(' .,')
                new_sentence = f'{wh_word} {do_form} {subject_text} {main_verb} {rest}?'

            variations.append({
                'text': new_sentence,
                'type': 'mood',
                'subtype': 'wh_question',
                'reason': '特殊疑问句',
                'complexity': parse_result.get('complexity', 1) + 1
            })

        return variations

    def _complex_sentence_expansion(self, parse_result: Dict) -> List[Dict]:
        """复杂句扩展"""
        variations = []
        sentence = parse_result['text']
        constituents = parse_result.get('constituents', {})

        if obj := constituents.get('object'):
            rp = 'who' if obj.get('text', '').lower() in ['teacher', 'student', 'professor'] else 'which'
            new_sentence = sentence.rstrip('.') + f', {rp} is very important.'
            variations.append({
                'text': new_sentence,
                'type': 'complex',
                'subtype': 'relative_clause',
                'reason': '定语从句扩展',
                'complexity': parse_result.get('complexity', 1) + 2
            })

        reasons = ['because it is necessary', 'since education is important', 'as we all know']
        for reason in reasons[:1]:
            new_sentence = sentence.rstrip('.') + f' {reason}.'
            variations.append({
                'text': new_sentence,
                'type': 'complex',
                'subtype': 'adverbial_clause_reason',
                'reason': '原因状语从句',
                'complexity': parse_result.get('complexity', 1) + 2
            })

        conditions = ['If I work hard', 'Unless I give up', 'As long as I persist']
        for condition in conditions[:1]:
            new_sentence = condition + ', ' + sentence[0].lower() + sentence[1:]
            variations.append({
                'text': new_sentence,
                'type': 'complex',
                'subtype': 'conditional_clause',
                'reason': '条件状语从句',
                'complexity': parse_result.get('complexity', 1) + 3
            })

        purposes = ['so that I can succeed', 'in order to improve myself', 'so as to achieve my goal']
        for purpose in purposes[:1]:
            new_sentence = sentence.rstrip('.') + f' {purpose}.'
            variations.append({
                'text': new_sentence,
                'type': 'complex',
                'subtype': 'purpose_clause',
                'reason': '目的状语从句',
                'complexity': parse_result.get('complexity', 1) + 2
            })

        return variations

    def _semantic_enrichment(self, parse_result: Dict) -> List[Dict]:
        """语义深化"""
        variations = []
        sentence = parse_result['text']
        constituents = parse_result.get('constituents', {})
        verb = constituents.get('verb', {})

        manners = ['carefully', 'diligently', 'with great enthusiasm', 'by using effective methods']
        for manner in manners[:2]:
            if verb:
                words = sentence.split()
                verb_pos = -1
                for i, w in enumerate(words):
                    if verb['text'].lower() in w.lower():
                        verb_pos = i
                        break
                if verb_pos > 0 and manner in ['carefully', 'diligently']:
                    words.insert(verb_pos + 1, manner)
                    new_sentence = ' '.join(words)
                else:
                    new_sentence = sentence.rstrip('.') + f' {manner}.'
                variations.append({
                    'text': new_sentence,
                    'type': 'enrichment',
                    'subtype': 'manner_adverbial',
                    'reason': f'添加方式: {manner}',
                    'complexity': parse_result.get('complexity', 1) + 1
                })

        time_expressions = ['every day', 'from Monday to Friday', 'for three hours', 'since last year']
        for time_exp in time_expressions[:2]:
            new_sentence = sentence.rstrip('.') + f' {time_exp}.'
            variations.append({
                'text': new_sentence,
                'type': 'enrichment',
                'subtype': 'time_adverbial',
                'reason': f'添加时间: {time_exp}',
                'complexity': parse_result.get('complexity', 1) + 1
            })

        locations = ['in the classroom', 'at school', 'in the library', 'on campus']
        for loc in locations[:1]:
            new_sentence = sentence.rstrip('.') + f' {loc}.'
            variations.append({
                'text': new_sentence,
                'type': 'enrichment',
                'subtype': 'locative_adverbial',
                'reason': f'添加地点: {loc}',
                'complexity': parse_result.get('complexity', 1) + 1
            })

        return variations

    def _reconstruct_sentence(self, parse_result: Dict, **kwargs) -> Optional[str]:
        """重建句子"""
        try:
            constituents = parse_result.get('constituents', {})
            subject = kwargs.get('subject', constituents.get('subject', {}).get('text', ''))
            verb = kwargs.get('verb', constituents.get('verb', {}).get('text', ''))
            obj = kwargs.get('object_noun', constituents.get('object', {}).get('text', ''))
            aux = kwargs.get('aux', [])

            parts = [subject.capitalize()] if subject else []
            parts.extend(aux)
            parts.append(verb) if verb else None
            if obj:
                parts.append(obj)

            sentence = ' '.join(parts) + '.'
            sentence = re.sub(r'\s+', ' ', sentence)
            sentence = sentence.replace(' .', '.')
            return sentence if len(sentence) > 5 else None
        except Exception:
            return None

    def _validate_sentence(self, sentence: str) -> bool:
        """验证句子语法正确性"""
        if not sentence or len(sentence) < 5:
            return False
        if not sentence[0].isupper():
            return False
        if not sentence[-1] in '.!?':
            return False

        errors = [
            r'\b(am|is|are|was|were)\s+(am|is|are|was|were)\b',
            r'\b(do|does|did)\s+(\w+ing)\b',
            r'\b(will|would)\s+(\w+ed)\b',
            r'\bhave\s+been\s+been\b',
            r'\s{2,}',
        ]
        for error_pattern in errors:
            if re.search(error_pattern, sentence, re.IGNORECASE):
                return False

        words = sentence.split()
        if len(words) >= 2:
            if words[0].lower() in ['i'] and words[1] in ['is', 'was']:
                return False
            if words[0].lower() in ['he', 'she', 'it'] and words[1] in ['are', 'were']:
                return False
        return True


# ============ 应用状态 ============

data_manager = WordNetDataManager()
analyzer = DeepSemanticAnalyzer(data_manager)
generator = GrammaticalSentenceGenerator(data_manager)

network = {
    'nodes': [
        {'id': 'n1', 'text': 'I am a teacher.', 'translation': '我是一名教师。', 'complexity': 1, 'mastery': 85},
        {'id': 'n2', 'text': 'I teach students English.', 'translation': '我教学生英语。', 'complexity': 2, 'mastery': 60},
        {'id': 'n3', 'text': 'Students are learning new concepts.', 'translation': '学生们正在学习新概念。', 'complexity': 3, 'mastery': 45}
    ],
    'connections': [
        {'id': 'c1', 'source': 'n1', 'target': 'n2', 'type': 'similarity', 'weight': 0.85},
        {'id': 'c2', 'source': 'n2', 'target': 'n3', 'type': 'progression', 'weight': 0.75}
    ]
}


def generate_id(prefix: str) -> str:
    """生成唯一ID"""
    timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
    random_str = str(random.randint(1000, 9999))
    return f'{prefix}_{timestamp}_{random_str}'


# ============ 语法验证函数 ============

def validate_grammar(sentence: str) -> Dict:
    """完整的语法验证函数"""
    issues = []
    warnings = []
    suggestions = []

    if not sentence or len(sentence.strip()) == 0:
        return {'is_valid': False, 'issues': ['句子为空'], 'warnings': [], 'suggestions': ['请输入一个句子'], 'sentence': sentence}

    if not sentence[0].isupper():
        issues.append('句子首字母未大写')
        suggestions.append('句子首字母应该大写')
    if sentence[-1] not in '.!?':
        issues.append('句子缺少结尾标点（. ! ?）')
        suggestions.append('句子末尾应该添加句号、问号或感叹号')

    words = sentence.split()
    word_count = len(words)
    if word_count < 2:
        issues.append('句子太短，至少需要2个单词')
        suggestions.append('句子应该包含主语和谓语')

    if len(words) >= 2:
        subject = words[0].lower()
        verb = words[1].lower()
        subject_verb_rules = {
            'i': {'singular': ['am', 'was', 'have', 'do'], 'plural': []},
            'he': {'singular': ['is', 'was', 'has', 'does'], 'plural': []},
            'she': {'singular': ['is', 'was', 'has', 'does'], 'plural': []},
            'it': {'singular': ['is', 'was', 'has', 'does'], 'plural': []},
            'you': {'singular': ['are', 'were', 'have', 'do'], 'plural': ['are', 'were', 'have', 'do']},
            'we': {'singular': [], 'plural': ['are', 'were', 'have', 'do']},
            'they': {'singular': [], 'plural': ['are', 'were', 'have', 'do']}
        }
        if subject in subject_verb_rules:
            rules = subject_verb_rules[subject]
            if verb in rules['singular'] and subject in ['we', 'they']:
                issues.append(f'主谓不一致: "{subject}" 不应该与 "{verb}" 搭配')
                suggestions.append(f'"{subject}" 应该用复数形式: are/were/have/do')
            elif verb in rules['plural'] and subject in ['he', 'she', 'it']:
                issues.append(f'主谓不一致: "{subject}" 不应该与 "{verb}" 搭配')
                suggestions.append(f'"{subject}" 应该用单数形式: is/was/has/does')

    will_pattern = r'\bwill\s+(\w+ed)\b'
    if re.search(will_pattern, sentence, re.IGNORECASE):
        issues.append('将来时 "will" 后面应该跟动词原形')

    double_neg_pattern = r'\b(not|never|no|nothing|nobody|nowhere)\s+\w+\s+(not|never|no|nothing|nobody|nowhere)\b'
    if re.search(double_neg_pattern, sentence, re.IGNORECASE):
        issues.append('检测到双重否定')
        suggestions.append('英语中应该避免双重否定，使用肯定表达')

    has_subject = False
    subject_words = ['I', 'you', 'he', 'she', 'it', 'we', 'they', 'the', 'a', 'an']
    for word in words[:3]:
        if word.lower() in subject_words or (word[0].isupper() and len(word) > 1):
            has_subject = True
            break
    if not has_subject and len(words) > 1:
        warnings.append('句子可能缺少明确的主语')

    has_verb = False
    aux_verbs = ['am', 'is', 'are', 'was', 'were', 'have', 'has', 'had', 'will', 'would', 'can', 'could']
    for word in words:
        if word.lower() in aux_verbs or word.endswith('ed') or word.endswith('ing'):
            has_verb = True
            break
    if not has_verb:
        issues.append('句子缺少动词')
        suggestions.append('每个句子都应该有一个动词')

    is_valid = len(issues) == 0
    return {
        'is_valid': is_valid,
        'issues': issues,
        'warnings': warnings,
        'suggestions': suggestions[:3] if suggestions else [],
        'sentence': sentence,
        'word_count': word_count,
        'has_subject': has_subject,
        'has_verb': has_verb,
        'grammar_score': 10 - min(len(issues) * 2, 10) if is_valid else max(0, 10 - len(issues) * 2)
    }


# ============ API 路由 ============

@app.route('/api/health', methods=['GET'])
def health_check():
    """健康检查"""
    return jsonify({
        'status': 'healthy',
        'version': '4.0-wordnet-based',
        'wordnet_available': data_manager.wordnet_available,
        'capabilities': ['wordnet_semantic_parsing', 'synonyms', 'hypernyms_hyponyms', 'semantic_chain']
    })


@app.route('/api/expand', methods=['POST'])
def expand_network():
    """扩展语义网络"""
    data = request.get_json()
    if not data or 'sentence' not in data:
        return jsonify({'error': '需要提供sentence字段'}), 400

    sentence = data['sentence']
    parse_result = analyzer.parse(sentence)
    variations = generator.generate_variations(parse_result, depth=2)
    valid_variations = [v for v in variations if validate_grammar(v['text'])['is_valid']]

    if not valid_variations:
        return jsonify({'success': False, 'message': '无法生成语法正确的扩展'}), 400

    new_nodes = []
    for var in valid_variations[:data.get('limit', 3)]:
        node = {
            'id': generate_id('exp'),
            'text': var['text'],
            'complexity': var.get('complexity', 2),
            'mastery': 0,
            'tags': ['auto_generated', var['type'], var['subtype']],
            'expansion_reason': var['reason'],
            'grammar_valid': True
        }
        new_nodes.append(node)
        network['nodes'].append(node)

    return jsonify({'success': True, 'new_nodes': new_nodes, 'parse_info': {'tense': parse_result.get('tense'), 'voice': parse_result.get('voice')}})


@app.route('/api/word/<word>', methods=['GET'])
def get_word(word):
    """获取单词信息 - 完全基于WordNet"""
    word_lower = word.lower()
    pos = request.args.get('pos', None)

    word_info = data_manager.get_word_info(word_lower, pos)
    verb_frame = data_manager.get_verb_frame(word_lower)
    noun_semantics = data_manager.get_noun_semantics(word_lower)

    pos_detected = []
    if data_manager.wordnet_available:
        try:
            from nltk.corpus import wordnet as wn
            synsets = wn.synsets(word_lower)
            pos_detected = list(set([syn.pos() for syn in synsets[:5]]))
            pos_map = {'n': 'noun', 'v': 'verb', 'a': 'adjective', 'r': 'adverb'}
            pos_detected = [pos_map.get(p, p) for p in pos_detected]
        except:
            pass

    return jsonify({
        'word': word,
        'pos': pos,
        'pos_detected': pos_detected,
        'wordnet_info': word_info,
        'definitions': word_info.get('definitions', []),
        'chinese_meanings': word_info.get('chinese_meanings', []),
        'synonyms': word_info.get('synonyms', []),
        'antonyms': word_info.get('antonyms', []),
        'hypernyms': word_info.get('hypernyms', []),
        'hyponyms': word_info.get('hyponyms', []),
        'semantic_chain': word_info.get('semantic_chain', []),
        'semantic_network': word_info.get('semantic_network', {}),
        'frequency': word_info.get('frequency', 3),
        'difficulty': word_info.get('difficulty', 3),
        'verb_frame': verb_frame,
        'noun_semantics': noun_semantics,
        'tense_forms': {tense: data_manager.get_tense_form(word_lower, tense) for tense in ['present', 'past', 'participle', 'perfect']} if verb_frame else None
    })


@app.route('/api/validate', methods=['POST'])
def validate_sentence():
    """验证句子语法"""
    data = request.get_json()
    if not data or 'sentence' not in data:
        return jsonify({'error': '需要提供sentence'}), 400
    result = validate_grammar(data['sentence'])
    return jsonify(result)


# ============ WordNet 语义关系 API ============

@app.route('/api/synonyms/<word>', methods=['GET'])
def get_word_synonyms(word):
    """获取同义词"""
    word_lower = word.lower()
    pos = request.args.get('pos', None)
    limit = int(request.args.get('limit', 10))
    synonyms = data_manager.get_synonyms(word_lower, pos, limit)
    return jsonify({'word': word, 'pos': pos, 'synonyms': synonyms, 'count': len(synonyms), 'source': 'WordNet'})


@app.route('/api/hypernyms/<word>', methods=['GET'])
def get_word_hypernyms(word):
    """获取上位词"""
    word_lower = word.lower()
    pos = request.args.get('pos', None)
    levels = int(request.args.get('levels', 3))
    hypernyms = data_manager.get_hypernyms(word_lower, pos, levels)
    return jsonify({'word': word, 'pos': pos, 'hypernyms': hypernyms, 'count': len(hypernyms), 'source': 'WordNet'})


@app.route('/api/hyponyms/<word>', methods=['GET'])
def get_word_hyponyms(word):
    """获取下位词"""
    word_lower = word.lower()
    pos = request.args.get('pos', None)
    limit = int(request.args.get('limit', 5))
    hyponyms = data_manager.get_hyponyms(word_lower, pos, limit)
    return jsonify({'word': word, 'pos': pos, 'hyponyms': hyponyms, 'count': len(hyponyms), 'source': 'WordNet'})


@app.route('/api/antonyms/<word>', methods=['GET'])
def get_word_antonyms(word):
    """获取反义词"""
    word_lower = word.lower()
    pos = request.args.get('pos', None)
    limit = int(request.args.get('limit', 5))
    antonyms = data_manager.get_antonyms(word_lower, pos, limit)
    return jsonify({'word': word, 'pos': pos, 'antonyms': antonyms, 'count': len(antonyms), 'source': 'WordNet'})


@app.route('/api/semantic-chain/<word>', methods=['GET'])
def get_word_semantic_chain(word):
    """获取语义链"""
    word_lower = word.lower()
    pos = request.args.get('pos', None)
    max_depth = int(request.args.get('max_depth', 6))
    chain = data_manager.get_semantic_chain(word_lower, max_depth, pos)
    return jsonify({'word': word, 'pos': pos, 'semantic_chain': chain, 'depth': len(chain), 'description': ' → '.join(chain), 'source': 'WordNet'})


@app.route('/api/semantic-relations/<word>', methods=['GET'])
def get_all_semantic_relations(word):
    """获取所有语义关系"""
    word_lower = word.lower()
    pos = request.args.get('pos', None)
    relations = data_manager.get_all_semantic_relations(word_lower, pos)
    return jsonify(relations)


@app.route('/api/semantic-expand', methods=['POST'])
def semantic_expand_sentence():
    """对句子进行语义扩展"""
    data = request.get_json()
    if not data or 'sentence' not in data:
        return jsonify({'error': '需要提供sentence字段'}), 400

    sentence = data['sentence']
    max_expansions = data.get('max_expansions', 5)

    expansions = []
    words = re.findall(r'\b[a-zA-Z]+\b', sentence)
    stop_words = {'a', 'an', 'the', 'is', 'am', 'are', 'was', 'were', 'be', 'been', 'being',
                  'i', 'you', 'he', 'she', 'it', 'we', 'they', 'to', 'for', 'in', 'on', 'at'}

    for word in set(words):
        word_lower = word.lower()
        if word_lower in stop_words or len(word_lower) < 3:
            continue
        hypernyms = data_manager.get_hypernyms(word_lower, levels=1)
        if hypernyms and hypernyms[0] != word_lower:
            expanded = hypernyms[0]
            if word[0].isupper():
                expanded = expanded[0].upper() + expanded[1:] if expanded else expanded
            new_sentence = sentence.replace(word, expanded, 1)
            validation = validate_grammar(new_sentence)
            expansions.append({
                'text': new_sentence,
                'original_word': word,
                'expanded_word': expanded,
                'type': 'hypernym',
                'reason': f'语义扩大: "{word}" → "{expanded}" (基于WordNet)',
                'grammar_valid': validation['is_valid']
            })
            if len(expansions) >= max_expansions:
                break

    valid_expansions = [e for e in expansions if e['grammar_valid']]
    return jsonify({'original': sentence, 'expansions': expansions, 'valid_expansions': valid_expansions, 'count': len(expansions), 'valid_count': len(valid_expansions), 'source': 'WordNet'})


@app.route('/api/search-words', methods=['GET'])
def search_words_api():
    """搜索单词（前缀匹配）"""
    prefix = request.args.get('prefix', '')
    limit = int(request.args.get('limit', 10))
    if not prefix:
        return jsonify({'words': []})
    words = dataset_manager.search_words(prefix, limit)
    return jsonify({'prefix': prefix, 'words': words, 'count': len(words)})


@app.route('/api/word-frequency/<word>', methods=['GET'])
def get_word_frequency(word):
    """获取单词词频等级"""
    frequency = dataset_manager.get_word_frequency(word)
    levels = {1: 'A1 (基础)', 2: 'A2 (初级)', 3: 'B1 (中级)', 4: 'B2 (中高级)', 5: 'C1 (高级)'}
    return jsonify({'word': word, 'frequency': frequency, 'level': levels.get(frequency, '未知'), 'description': 'CEFR等级' if frequency <= 5 else '未评级'})


@app.route('/api/wordnet-status', methods=['GET'])
def wordnet_status():
    """检查 WordNet 状态"""
    return jsonify({'wordnet_available': data_manager.wordnet_available, 'source': 'WordNet + Built-in Dictionary'})


# ============ 用户认证 API ============

@app.route('/api/auth/register', methods=['POST'])
def register():
    """用户注册"""
    data = request.get_json()
    username = data.get('username')
    password = data.get('password')
    email = data.get('email')
    if not username or not password:
        return jsonify({'error': '用户名和密码不能为空'}), 400
    user_id = UserManager.create_user(username, password, email)
    if user_id:
        return jsonify({'success': True, 'message': '注册成功', 'user': {'id': user_id, 'username': username}})
    return jsonify({'error': '用户名已存在'}), 400


@app.route('/api/auth/login', methods=['POST'])
def login():
    """用户登录"""
    data = request.get_json()
    username = data.get('username')
    password = data.get('password')
    user = UserManager.verify_user(username, password)
    if user:
        session['user_id'] = user['id']
        session['username'] = user['username']
        return jsonify({'success': True, 'message': '登录成功', 'user': user})
    return jsonify({'error': '用户名或密码错误'}), 401


@app.route('/api/auth/logout', methods=['POST'])
def logout():
    """用户登出"""
    session.clear()
    return jsonify({'success': True, 'message': '已登出'})


@app.route('/api/auth/status', methods=['GET'])
def auth_status():
    """获取登录状态"""
    if 'user_id' in session:
        user = UserManager.get_user(session['user_id'])
        return jsonify({'logged_in': True, 'user': user})
    return jsonify({'logged_in': False})


# ============ 随机词汇 API ============

@app.route('/api/random-word', methods=['GET'])
def get_random_word():
    """获取随机词汇"""
    if 'user_id' not in session:
        return jsonify({'error': '请先登录'}), 401

    difficulty = request.args.get('difficulty', type=int)
    use_recommendation = request.args.get('recommend', 'false').lower() == 'true'

    if use_recommendation:
        word_info = RandomWordManager.get_word_by_level(session['user_id'], data_manager)
    else:
        word_info = RandomWordManager.get_random_word(difficulty)

    wordnet_info = data_manager.get_word_info(word_info['word'])
    semantic_chain = data_manager.get_semantic_chain(word_info['word'], max_depth=4)
    RandomWordManager.record_history(session['user_id'], word_info['word'])

    return jsonify({
        'word': word_info['word'],
        'type': word_info['type'],
        'chinese': word_info['chinese'],
        'difficulty': word_info['difficulty'],
        'wordnet_info': wordnet_info,
        'semantic_chain': semantic_chain,
        'suggested_usage': _get_suggested_usage(word_info['word']),
        'example_sentences': _get_example_sentences(word_info['word'])
    })


def _get_suggested_usage(word: str) -> str:
    suggestions = {
        'teacher': '常用于表示教育工作者，如 "a math teacher", "my English teacher"',
        'student': '表示学习者，如 "a university student", "a bright student"',
        'learn': '表示获取知识，常与 "to" 搭配，如 "learn to swim", "learn from mistakes"',
        'teach': '表示传授知识，如 "teach someone something", "teach a lesson"',
        'knowledge': '表示知识，常用搭配 "acquire knowledge", "share knowledge"',
    }
    return suggestions.get(word, f'"{word}" 是一个常用的英语词汇')


def _get_example_sentences(word: str) -> List[str]:
    examples = {
        'teacher': ['She is a dedicated teacher.', 'The teacher explains the lesson clearly.'],
        'student': ['He is a hardworking student.', 'The students are listening carefully.'],
        'learn': ['I want to learn English.', 'Children learn through play.'],
        'teach': ['She teaches mathematics.', 'Experience teaches us valuable lessons.'],
        'knowledge': ['Knowledge is power.', 'He has deep knowledge of history.'],
    }
    return examples.get(word, [f'This is a good example using "{word}".'])


@app.route('/api/random-word/feedback', methods=['POST'])
def random_word_feedback():
    """提交随机词汇反馈"""
    if 'user_id' not in session:
        return jsonify({'error': '请先登录'}), 401

    data = request.get_json()
    word = data.get('word')
    is_known = data.get('is_known', False)
    response_time = data.get('response_time')

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        '''UPDATE random_word_history 
           SET is_known = ? 
           WHERE user_id = ? AND word = ? AND is_known = 0
           ORDER BY shown_at DESC LIMIT 1''',
        (1 if is_known else 0, session['user_id'], word)
    )
    conn.commit()
    conn.close()

    if is_known:
        VocabularyManager.add_record(session['user_id'], word, word_type='unknown', context='random_word_practice')

    return jsonify({'success': True})


@app.route('/api/random-word/history', methods=['GET'])
def get_random_word_history():
    """获取随机词汇历史"""
    if 'user_id' not in session:
        return jsonify({'error': '请先登录'}), 401
    limit = request.args.get('limit', 20, type=int)
    history = RandomWordManager.get_history(session['user_id'], limit)
    return jsonify({'history': history})


# ============ 词汇记录 API ============

@app.route('/api/vocabulary/records', methods=['GET'])
def get_vocabulary_records():
    """获取词汇记录"""
    if 'user_id' not in session:
        return jsonify({'error': '请先登录'}), 401
    limit = request.args.get('limit', 50, type=int)
    sort_by = request.args.get('sort_by', 'last_reviewed')
    records = VocabularyManager.get_records(session['user_id'], limit, sort_by)
    return jsonify({'records': records})


@app.route('/api/vocabulary/statistics', methods=['GET'])
def get_vocabulary_statistics():
    """获取词汇统计"""
    if 'user_id' not in session:
        return jsonify({'error': '请先登录'}), 401
    stats = VocabularyManager.get_statistics(session['user_id'])
    return jsonify({'statistics': stats})


@app.route('/api/vocabulary/update', methods=['POST'])
def update_vocabulary():
    """更新词汇掌握程度"""
    if 'user_id' not in session:
        return jsonify({'error': '请先登录'}), 401
    data = request.get_json()
    word = data.get('word')
    mastery_delta = data.get('mastery_delta', 1)
    if not word:
        return jsonify({'error': '缺少单词'}), 400
    VocabularyManager.update_mastery(session['user_id'], word, mastery_delta)
    return jsonify({'success': True})


@app.route('/api/vocabulary/add', methods=['POST'])
def add_vocabulary():
    """添加词汇记录"""
    if 'user_id' not in session:
        return jsonify({'error': '请先登录'}), 401
    data = request.get_json()
    word = data.get('word')
    word_type = data.get('type')
    context = data.get('context')
    notes = data.get('notes')
    if not word:
        return jsonify({'error': '缺少单词'}), 400
    record_id = VocabularyManager.add_record(session['user_id'], word, word_type, context, notes)
    return jsonify({'success': True, 'record_id': record_id})


# ============ 句子分析 API ============

@app.route('/api/analyze', methods=['POST'])
def analyze_sentence():
    """深度分析句子"""
    data = request.get_json()
    if not data or 'sentence' not in data:
        return jsonify({'error': '需要提供sentence字段'}), 400

    sentence = data['sentence']
    parse_result = analyzer.parse(sentence)
    variations = generator.generate_variations(parse_result, depth=data.get('depth', 2))

    validated = []
    for var in variations:
        validation = validate_grammar(var['text'])
        var['grammar_check'] = validation
        if validation['is_valid']:
            validated.append(var)

    if 'user_id' in session:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            '''INSERT INTO sentence_history (user_id, original_sentence, analysis_result)
               VALUES (?, ?, ?)''',
            (session['user_id'], sentence, json.dumps(parse_result, default=str))
        )
        conn.commit()
        conn.close()

        words = re.findall(r'\b[a-zA-Z]{3,}\b', sentence.lower())
        stop_words = {'the', 'a', 'an', 'is', 'am', 'are', 'was', 'were', 'be', 'been', 'being',
                      'i', 'you', 'he', 'she', 'it', 'we', 'they', 'to', 'for', 'in', 'on', 'at'}
        for word in set(words):
            if word not in stop_words:
                VocabularyManager.add_record(session['user_id'], word, word_type='sentence_context', context=sentence)

    return jsonify({
        'original': sentence,
        'parse': parse_result,
        'variations': validated[:data.get('limit', 5)],
        'total_generated': len(variations),
        'valid_count': len(validated)
    })


# ============ 前端页面 ============

@app.route('/')
def index():
    """返回前端页面"""
    return render_template('index.html')


@app.route('/app')
def app_page():
    """应用主页面"""
    return render_template('app.html')


# ============ 启动 ============
if __name__ == '__main__':
    print('=' * 60)
    print('🚀 基于WordNet的深度语义学习系统 v4.0')
    print('✓ 用户认证系统')
    print('✓ 随机词汇功能')
    print('✓ 词汇记录功能')
    print('✓ 学习统计')
    print('✓ 公开数据集查询 (WordNet + 内置词典)')
    print('✓ 上位词/下位词查询')
    print('✓ 语义链查询')
    print('=' * 60)

    try:
        app.run(host='0.0.0.0', port=5000, debug=True)
    except Exception as e:
        print(f"\n✗ 启动失败: {e}")