# 同义词数据集使用说明

## 推荐方式：使用 NLTK WordNet
```bash
pip install nltk
python -c "import nltk; nltk.download('wordnet')"
```
```python
from nltk.corpus import wordnet as wn
synonyms = wn.synsets('good')
for syn in synonyms:
    print(syn.name(), syn.definition())
```

## 内置备用数据
- `builtin_synonyms.json`: 基础同义词词典
- `semantic_hierarchy.json`: 语义层级关系
