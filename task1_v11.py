"""
Максимальная цена покупателя в диалоге Авито (v11: offer/reference context).

Запуск:  python3 task1_v11.py [папка_с_csv] [папка_для_результатов]
Нужны: pandas, numpy, scipy, scikit-learn, lightgbm.

Выход (в папке результатов):
  answer.csv             chat_id,target_price для test.csv (формат Stepik)
  oof_errors.csv         ошибки на train+val (предсказания кросс-валидации)
  coverage_misses.csv    диалоги train+val, где target не нашёлся среди кандидатов
"""
import csv
import json
import os
import pickle
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold, KFold
import lightgbm as lgb

warnings.filterwarnings('ignore')
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
DATA_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
OUT_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(".")
OUT_DIR.mkdir(parents=True, exist_ok=True)
VERTICALS = ['Goods', 'Transport', 'Realty', 'Services']
FOLDS = 4

# --------------------------------------------------------------------------
# 1. Кандидаты
#    Одно число даёт несколько «вариантов написания» (с точкой / без, «50 к» / «50»,
#    с хвостом «максимум», «нал», «за квадрат», валютой словом, весь диапазон,
#    составная сумма «1м 400т»). Какой вариант считать ответом, решает модель.
# --------------------------------------------------------------------------
L = r'[A-Za-zА-Яа-яЁё]'
# Группировка тысяч без пробела после пунктуации (1,500), либо обычным пробелом (1 500).
# Запись '450, 500' разбираем как два предложения, а не как 450500.
NUM = (r"(?:\d{1,3}(?:[.,'’]\d{3})+(?:[.,]\d+)?"
       r"|\d{1,3}(?:[ \xa0\u202f]\d{3})+(?:[.,]\d+)?"
       r"|\d{4,}(?:[ \xa0\u202f]\d{3})+"
       r"|\d{1,3}(?:[.:]\d{3})+"
       r"|\d+(?:[.,]\d+)?)(?!\d)")
CURA = r'(?:руб[а-яё]*\.?|р[эе]?\.?|дирх[а-яё]*|долл[а-яё]*|usd|евро|тенге)'
CURS = r'[₽$€]'
MAG = (r'(?:тыс[а-яё]*\.?|тысяч[а-яё]*|тисяч[а-яё]*|тыщ[а-яё]*|тищ[а-яё]*|т\.?\s?р\.?|млн\.?|мил(?:л?ион[а-яё]*|ь)?|'
       r'лям[а-яё]*|м\.?\s?[лр]\.?|штук[а-яё]*|ток|тыч[а-яё]*|тиш[а-яё]*|тч|лур[а-яё]*|[оo]{3})')
SHORT = r'(?:кк|kk|к|k|тч|т|м|л)\.?'
SEP = r'[.,:]?\s?'
SUFA = (rf'(?:{SEP}{MAG}(?:\s?{CURA}|\s?{CURS})?|{SEP}{SHORT}(?:\s?{CURA}|\s?{CURS})?'
        rf'|{SEP}{CURA})(?!{L})')
SUF = rf'(?:{SUFA}|\s?{CURS})'
PAT = re.compile(rf'(?<!\d)(?<!\d[.,])(?P<num>{NUM})(?P<suf>{SUF})?', re.I)
PRE = re.compile(
    rf'(?<![\wа-яё])(?P<pm>тыс[а-яё]*\.?|тысяч[а-яё]*|тисяч[а-яё]*|тыщ[а-яё]*|тищ[а-яё]*|мил(?:л?ион[а-яё]*)?|млн\.?|лям[а-яё]*)'
    rf'\s?(?P<num>{NUM})', re.I)
UNIT = re.compile(
    r'\s?(?:за|в|/)\s?(?:\d+\s*)?(?:кв\.?\s?м\.?|квадрат[а-яё]*|м2|м²|час[а-яё]*|сутк[а-яё]*|день|'
    r'месяц[а-яё]*|мес\.?|недел[а-яё]*|смен[а-яё]*|метр[а-яё]*|шт\.?|штук[а-яё]*|'
    r'человек[а-яё]*|чел\.?|кг|килограмм[а-яё]*|грамм[а-яё]*|гр\.?|'
    r'куб(?:\.?\s?м\.?)?|м3|м³|литр[а-яё]*|тонн[а-яё]*|камень[а-яё]*)', re.I)
MAXW = re.compile(r'\s?(?:максимум|макс\b\.?)', re.I)
TAIL = re.compile(r'[.\s]?(?:нал[а-яё]*|налич[а-яё]*)|\s?\+\s?[а-яё]+|\s+камень[а-яё]*', re.I)
CURTAIL = re.compile(r'\s?(?:руб[а-яё]*\.?|рэ|р\.?|₽|доллар[а-яё]*|евро|дирхам[а-яё]*|тенге)(?![а-яё])', re.I)
PREP = re.compile(r'(?:^|\s)(?:за|до|по|на|от)\s*$', re.I)
RANGE_SEP = re.compile(r'\s*(?:-|–|—|до|и до|\.\.+)\s*', re.I)
STRIP_CHARS = ' . '
M6 = re.compile(r'[.,:]?\s?(?:кк|kk|млн|мил|лям|м\.?\s?[лр]|м(?![а-яё])|л(?![а-яё]))', re.I)
M3 = re.compile(r'[.,:]?\s?(?:тыс|тысяч|тисяч|тыщ|тищ|тыч|тиш|тч|тр|т(?![а-яё])|к(?![а-яё])|k(?![a-z])|штук|ток|[оo]{3})', re.I)
ONLYNUM = re.compile(r'(?:к|k|т|м|л|р|штук[а-яё]*)', re.I)
FLAGS = ('v_dot', 'v_numonly', 'v_unit', 'v_max', 'v_range', 'v_prefix',
         'v_tail', 'v_combo', 'v_cur')

_N = {'один': 1, 'одна': 1, 'одну': 1, 'одно': 1, 'два': 2, 'две': 2, 'три': 3, 'четыре': 4,
      'пять': 5, 'шесть': 6, 'семь': 7, 'восемь': 8, 'девять': 9, 'десять': 10,
      'одиннадцать': 11, 'двенадцать': 12, 'тринадцать': 13, 'четырнадцать': 14,
      'пятнадцать': 15, 'шестнадцать': 16, 'семнадцать': 17, 'восемнадцать': 18,
      'девятнадцать': 19, 'двадцать': 20, 'тридцать': 30, 'сорок': 40, 'пятьдесят': 50,
      'шестьдесят': 60, 'семьдесят': 70, 'восемьдесят': 80, 'девяносто': 90, 'сто': 100,
      'двести': 200, 'триста': 300, 'четыреста': 400, 'пятьсот': 500, 'шестьсот': 600,
      'семьсот': 700, 'восемьсот': 800, 'девятьсот': 900,
      'двестипятьдесят': 250, 'двестиписят': 250, 'полтора': 1.5, 'полторы': 1.5,
      'полтинник': 50, 'полтинника': 50, 'полтос': 50, 'десятку': 10, 'десятка': 10,
      'двух': 2, 'двум': 2, 'трех': 3, 'трёх': 3, 'трем': 3, 'трём': 3,
      'четырех': 4, 'четырёх': 4, 'пяти': 5, 'шести': 6, 'семи': 7, 'восьми': 8,
      'девяти': 9, 'десяти': 10, 'двадцати': 20, 'тридцати': 30, 'сорока': 40,
      'пятидесяти': 50, 'шестидесяти': 60, 'семидесяти': 70, 'восьмидесяти': 80,
      'девяноста': 90, 'единичка': 1, 'единичку': 1, 'единички': 1,
      'двушку': 2, 'двушка': 2, 'трешку': 3, 'трёшку': 3, 'трешка': 3,
      'пятерку': 5, 'пятёрку': 5, 'пятерка': 5, 'пятёрка': 5,
      'трехсот': 300, 'трёхсот': 300, 'пятьсят': 50}
_M = {'тысяча': 1e3, 'тысячи': 1e3, 'тысячу': 1e3, 'тысяч': 1e3, 'тыща': 1e3, 'тыщи': 1e3,
      'тыщу': 1e3, 'тыщ': 1e3, 'косарь': 1e3, 'косаря': 1e3, 'косарей': 1e3,
      'сотня': 100, 'сотни': 100, 'сотен': 100, 'сотню': 100, 'сотку': 100, 'сотка': 100,
      'миллион': 1e6, 'миллиона': 1e6, 'миллионов': 1e6, 'мильон': 1e6,
      'мильона': 1e6, 'мильонов': 1e6, 'лимон': 1e6, 'лимона': 1e6, 'лимонов': 1e6,
      'лям': 1e6, 'ляма': 1e6, 'лямов': 1e6, 'млн': 1e6, 'полмиллиона': 5e5,
      'тыс': 1e3, 'тыща': 1e3}
WORD = re.compile(r'[а-яё]+', re.I)
WORD_PRICE_CONTEXT = re.compile(
    r'максимум|макс\.?|бюджет|потолок|лимит|не больше|не более|в пределах|\bдо\b|\bза\b|'
    r'предлагаю|предложу|предлага|готов|готова|куплю|заберу|возьму|дам\b|заплачу|оплачу|'
    r'на руках|могу предложить|могу дать|собрал|накопил|рассчитываю|тысяч за', re.I)
WORD_SPECIAL = re.compile(r'\bпол\s+цен[а-яё]*\b', re.I)


def mask(text):
    """Прячем \\uD83D-эскейпы и теги <IMAGE>/<PERSON_NAME-#0> (длина сохраняется)."""
    t = re.sub(r'\\u[0-9a-fA-F]{4}', lambda m: ' ' * len(m.group(0)), text)
    return re.sub(r'<[^<>\n]{1,40}>', lambda m: ' ' * len(m.group(0)), t)


def to_float(num):
    """Преобразует числовую часть денежного выражения в число.

    Точка, запятая и двоеточие могут выступать разделителями тысяч
    (например, 500:000 или 1.200.000). Запятая/точка с не-трёхзначной
    последней группой трактуется как десятичный разделитель.
    """
    s = re.sub(r'\s+', '', str(num))
    s = s.replace('’', "'").replace('‘', "'").replace("'", '')
    if not s:
        raise ValueError(f'Пустая числовая часть: {num!r}')
    if not re.fullmatch(r'\d+(?:[.,:]\d+)*', s):
        raise ValueError(f'Неожиданный формат числовой части {num!r} -> {s!r}')

    parts = re.split(r'[.,:]', s)
    separators = re.findall(r'[.,:]', s)
    if len(parts) == 1:
        return float(parts[0])

    # Все блоки после первого имеют по три цифры: это разделители тысяч.
    # Сюда, в частности, попадает формат 500:000, вызвавший предыдущую ошибку.
    if 1 <= len(parts[0]) <= 3 and all(len(part) == 3 for part in parts[1:]):
        return float(''.join(parts))

    # Смешанная запись с десятичной частью: 1.234,56 или 1,234.56.
    # Допускаем перед десятичной частью группы тысяч через точку/запятую/двоеточие.
    last_sep = separators[-1]
    integer_parts = parts[:-1]
    valid_grouped_integer = (
        1 <= len(integer_parts[0]) <= 3
        and all(len(part) == 3 for part in integer_parts[1:])
    )
    if last_sep in '.,' and len(parts[-1]) != 3 and valid_grouped_integer:
        integer_part = ''.join(integer_parts)
        return float(integer_part + '.' + parts[-1])

    # Обычная десятичная запись: 1,5 или 1.25.
    if len(parts) == 2 and separators[0] in '.,':
        return float(parts[0] + '.' + parts[1])

    # Защитный вариант для необычной пунктуации: не падаем на преобразовании.
    # Числовые разделители в таком случае считаем разделителями групп.
    return float(''.join(parts))

def get_mult(suf):
    s = suf or ''
    if M6.match(s):
        return 1e6, True
    if M3.match(s):
        return 1e3, True
    return 1.0, False


def variant(text, s, e, **fl):
    d = dict(span=text[s:e], start=s, end=e, **{k: 0 for k in FLAGS})
    d.update(fl)
    return d


def new_item(s, e, raw, mult, explicit, variants, is_word=0, is_prefix=0):
    return dict(start=s, end=e, raw=raw, mult=mult, explicit=explicit, in_range=0,
                is_upper=0, is_word=is_word, is_prefix=is_prefix, variants=variants)


def scan_digits(mt, text):
    items = []
    for m in PAT.finditer(mt):
        full, s, e = m.group(0), m.start(), m.end()
        suf, num = m.group('suf') or '', m.group('num')
        base_end = e - (len(full) - len(full.rstrip(STRIP_CHARS)))
        if base_end <= s:
            continue
        mult, explicit = get_mult(suf)
        vs = [variant(text, s, base_end)]
        if e > base_end and text[e - 1] == '.':
            vs.append(variant(text, s, e, v_dot=1))
        if suf and ONLYNUM.fullmatch(suf.strip(' .,:')):
            vs.append(variant(text, s, s + len(num), v_numonly=1))
        for rx, flag in ((UNIT, 'v_unit'), (MAXW, 'v_max'), (TAIL, 'v_tail')):
            mm = rx.match(mt, base_end)
            if mm:
                vs.append(variant(text, s, mm.end(), **{flag: 1}))
                end2 = mm.end()
                while end2 > base_end and text[end2 - 1] in STRIP_CHARS:
                    end2 -= 1
                if end2 != mm.end() and end2 > base_end:
                    vs.append(variant(text, s, end2, **{flag: 1}))
        items.append(new_item(s, base_end, to_float(num), mult, explicit, vs))
    return items


def scan_prefix(mt, text):
    items = []
    for m in PRE.finditer(mt):
        mult, _ = get_mult(m.group('pm'))
        s, e = m.start(), m.end()
        items.append(new_item(s, e, to_float(m.group('num')), mult, True,
                              [variant(text, s, e, v_prefix=1)], is_prefix=1))
    return items


def scan_words(mt, text):
    toks = [(m.start(), m.end(), m.group(0).lower()) for m in WORD.finditer(mt)]
    runs, cur = [], []
    for t in toks:
        if t[2] in _N or t[2] in _M:
            gap = mt[cur[-1][1]:t[0]] if cur else None
            if cur and gap != '' and gap.strip() == '':
                cur.append(t)
            else:
                if cur:
                    runs.append(cur)
                cur = [t]
        else:
            if cur:
                runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    items = []
    for run in runs:
        total, part = 0.0, 0.0
        for _, _, w in run:
            if w in _N:
                part += _N[w]
            else:
                mm = _M[w]
                if mm >= 1e3:
                    total += (part or 1) * mm
                    part = 0.0
                else:
                    part = (part or 1) * mm
        total += part
        s, e = run[0][0], run[-1][1]
        left_context = mt[max(0, s - 45):s]
        if total < 10 and not (len(run) == 1 and (run[0][2] in ('полтора', 'полторы') or
                                                  PREP.search(left_context) or
                                                  WORD_PRICE_CONTEXT.search(left_context))):
            continue
        vs = [variant(text, s, e)]
        mc = CURTAIL.match(mt, e)
        if mc:
            vs.append(variant(text, s, mc.end(), v_cur=1))
        items.append(new_item(s, e, total, 1.0, total >= 1000, vs, is_word=1))
    for m in WORD_SPECIAL.finditer(mt):
        s, e = m.span()
        items.append(new_item(s, e, 0.5, 1.0, False, [variant(text, s, e)], is_word=1))
    for m in re.finditer(r'\bпару\s+т\b', mt, re.I):
        s, e = m.span()
        items = [it for it in items if not (it['start'] < e and s < it['end'])]
        items.append(new_item(s, e, 2.0, 1e3, True, [variant(text, s, e)], is_word=1))
    return items


def scan(text):
    mt = mask(text)
    d = scan_digits(mt, text)
    w = [x for x in scan_words(mt, text)
         if not any(x['start'] < y['end'] and y['start'] < x['end'] for y in d)]
    items = sorted(d + scan_prefix(mt, text) + w, key=lambda x: (x['start'], x['end']))
    core = [x for x in items if not x['is_prefix']]
    for a, b in zip(core, core[1:]):
        gap = mt[a['end']:b['start']]
        if RANGE_SEP.fullmatch(gap):
            a['in_range'], b['in_range'], b['is_upper'] = 1, 1, 1
            if not a['explicit'] and b['explicit'] and not a['is_word']:
                a['mult'], a['explicit'] = b['mult'], True
            b['variants'].append(variant(text, a['start'], b['end'], v_range=1))
        elif (a['explicit'] and a['mult'] == 1e6 and not a['is_word'] and gap.strip() == ''
              and len(gap) <= 1 and (b['mult'] == 1e3 or (b['mult'] == 1.0 and b['raw'] < 1000))):
            second = b['raw'] * (b['mult'] if b['mult'] == 1e3 else 1e3)
            b['variants'].append(variant(text, a['start'], b['end'], v_combo=1,
                                         val=a['raw'] * 1e6 + second))
    return items


# --- словарные признаки: что стоит слева/справа от суммы (в пределах предложения) ---
RX = {
    'f_past': re.compile(r'нашел|нашёл|нашла|нашли|брал|взял|купил|покупал|предлагал|давал|дали|'
                         r'сказал|оценил|оценивал|в другом|у других|стоил|стоило|было|раньше|'
                         r'ранее|вчера|платил|заплатил|продавал|отдал|выходит|отдавали|покупали'),
    'f_seller': re.compile(r'у вас|в вашем|ваш|в объявлени|указан|написан|прайс|цена|цену|цены|'
                           r'стоит|стоимост|по чем|сколько|ценник|выставлен'),
    'f_offer': re.compile(r'могу|готов|предлага|предложу|заберу|возьму|куплю|дам\b|дадим|согласен|'
                          r'согласна|устроит|подойд|давайте|сделаете|сможете|отдадите|продадите|'
                          r'уступите|скинете|сбросите|рассмотр|заплачу|оплачу|найду|за$'),
    'f_budget': re.compile(r'бюджет|максимум|макс|край|потолок|не больше|не более|не выше|\bдо\b|только|'
                           r'всего|хотя бы|лимит|рассчитыва|планиру|собрал|накопил|на руках|больше нет'),
    'f_cmp': re.compile(r'дорого|дешевле|дороже|других|конкурент|другом|другие|завышен|дороговато|рынок'),
    'f_reference': re.compile(r'мне предлаг|предлагают|у других|в другом объявлени|на авито|в объявлени|'
                              r'за .* отда[ею]т|за .* продавал|видел за|нашел за|нашёл за|'
                              r'говорили за|сказали за|ценник стоит|указана цена|на мешке|сейчас цена|платим по|'
                              r'закупаем по|в магазине|в рознице'),
    'f_competitor': re.compile(r'конкурент|у других|другие варианты|на авито|на рынке|рынок|'
                               r'в другом месте|мне предлаг|там предлагают|уже продают|на мешке|у нас сейчас цена|'
                               r'сейчас платим|закупаем по|покупаем по|в магазине'),
    'f_reject': re.compile(r'дорого|не готов|не готова|не потян|не устро|не подходит|не интерес|'
                           r'не могу|нет столько|не больше|не более|не соглас|не рассматриваю'),
    'f_question': re.compile(r'сколько|какая цена|какая стоимость|за сколько|сколько стоит|'
                             r'есть ли|возможн|торг умест|последн|окончательн'),
    'f_exchange': re.compile(r'обмен|доплат|с вашей доплат|с моей доплат|в зач[её]т|вместо|обменяю'),
    'f_delivery': re.compile(r'доставк|пересылк|такси|сдэк|авито доставк|привез|отправ'),
    'f_measure': re.compile(r'л\.?\s?с\.?|литр[а-яё]*|куб|объ[её]м|двигател|пробег|\bкм\b|'
                            r'\bгод\b|\bлет\b|\bсм\b|\bмм\b|кв\.?\s?м|м²|'
                            r'человек|пассажир|час[а-яё]*|сутк[а-яё]*|месяц[а-яё]*'),
    'f_phone': re.compile(r'телефон|номер|позвон|связ|код подтверждени|контакт'),
    # Новые признаки v11: отличаем собственный бюджет от справочной/чужой цены.
    'f_price_source': re.compile(r'у нас сейчас цена|сейчас платим|платим по|обходится по|закупаем по|'
                                 r'покупаем по|на мешке|на авито|в магазине|в рознице|у других|'
                                 r'у конкурен|на рынке|видел за|видела за|нашел за|нашла за|'
                                 r'предлагали за|предлагали по|там по|у них по|в другом месте'),
    'f_strong_offer': re.compile(r'готов\w*|могу предложить|предлагаю|предложу|заберу|куплю|'
                                 r'возьму|отдам за|дам за|заплачу|оплачу|согласен|согласна|'
                                 r'устроит за|подойдет за|подойдёт за'),
    'f_strong_budget': re.compile(r'бюджет|максимум|макс\.?|крайняя сумма|потолок|лимит|'
                                  r'у меня всего|всего есть|на руках|больше нет|не больше|'
                                  r'не более|не выше|в пределах|рассчитываю на|могу потратить'),
    'f_seller_quote': re.compile(r'у вас же написано|вы же писали|цена в объявлени|как указано|'
                                 r'выставили за|указано за|стоит в объявлени|вы просите|'
                                 r'ваша цена|ваш ценник|по вашей цене'),
    'f_hypothetical': re.compile(r'если бы|будто|как будто|в дкп|завысить стоимость|'
                                 r'банк переведет|банк перечислит|представим|допустим'),
    'f_too_high': re.compile(r'дорого|дороговато|много|лишнего|перебор|не потяну|'
                             r'не подходит|не вариант|слишком дорого|высоковато'),
}
PREV_ASK = re.compile(r'сколько|какая|ваша цена|ваш бюджет|предлож|бюджет|во сколько|цену|цена|'
                      r'стоимост|по чем|за сколько|окончательн|последн')
CLAUSE_END = re.compile(r'[!?\n;]|\.\s')


def left_clause(text, pos):
    return CLAUSE_END.split(text[max(0, pos - 80):pos])[-1].lower()


def right_clause(text, pos):
    seg = text[pos:pos + 60]
    m = CLAUSE_END.search(seg)
    cut = seg[:m.end()] if m else seg
    return (seg[:m.start()] if m else seg).lower(), int('?' in cut)


def lex_flags(text, s, e):
    lc = left_clause(text, s)
    rc, rq = right_clause(text, e)
    d = {}
    for k, rx in RX.items():
        d[k + '_l'] = int(bool(rx.search(lc)))
        d[k + '_r'] = int(bool(rx.search(rc)))
    d['f_q_r'] = rq
    d['left_len'] = len(lc.strip())
    d['lc_txt'] = norm(lc.strip()[-60:])
    d['rc_txt'] = norm(rc.strip()[:30]) + (' ?' if rq else '')
    return d


def norm(t):
    return re.sub(r'\d+', 'N', t.lower())


def window_text(prefix, window, n, reverse=False):
    toks = re.findall(r'\w+', window)
    near = list(reversed(toks))[:n] if reverse else toks[:n]
    return ' '.join(toks) + ' ' + ' '.join(f'{prefix}{i + 1}_{w}' for i, w in enumerate(near))


def build_candidates(df):
    rows = []
    for di, (cid, vert, msgs) in enumerate(zip(df.chat_id, df.vertical, df.msgs)):
        per_msg = [scan(m.get('text', '') or '') for m in msgs]
        big = [it['raw'] * it['mult'] for items in per_msg for it in items
               if it['raw'] * it['mult'] >= 1000]
        ref = float(np.median(big)) if big else 0.0
        seller_last, buyer_max, loc = 0.0, 0.0, 0
        seller_vals = set()
        prev_seller_text = ''
        for i, (msg, items) in enumerate(zip(msgs, per_msg)):
            text = msg.get('text', '') or ''
            side = bool(msg.get('side'))
            for it in items:
                val, scaled = it['raw'] * it['mult'], 0
                if it['mult'] == 1.0 and it['raw'] < 1000 and ref >= 1000 and not it['explicit']:
                    if 0.05 <= it['raw'] * 1000 / ref <= 3:
                        val, scaled = it['raw'] * 1000, 1
                it['val'], it['scaled'] = val, scaled
            if side:
                if items:
                    seller_last = items[-1]['val']
                    seller_vals.update(round(it['val']) for it in items)
                prev_seller_text = text
                continue
            prev_msg = msgs[i - 1] if i > 0 else None
            prev_ask = int(bool(prev_msg and PREV_ASK.search((prev_msg.get('text') or '').lower())))
            prev_side = int(bool(prev_msg and prev_msg.get('side')))
            n_buyer = sum(1 for m_ in msgs if not m_.get('side'))
            buyer_msg_idx = sum(1 for m_ in msgs[:i + 1] if not m_.get('side')) - 1
            buyer_msgs_before = buyer_msg_idx
            buyer_msgs_after = n_buyer - buyer_msg_idx - 1
            seller_msgs_before = sum(1 for m_ in msgs[:i] if m_.get('side'))
            seller_msgs_after = sum(1 for m_ in msgs[i + 1:] if m_.get('side'))
            # Контекст до и после суммы: для максимального бюджета покупателя
            # часто важны последующие реплики, где он повышает/уточняет предложение.
            prev_msgs = msgs[max(0, i - 3):i]
            future_msgs = msgs[i + 1:i + 3]
            prev_txt = ' | '.join(('ПРОДАВЕЦ: ' if m_.get('side') else 'ПОКУПАТЕЛЬ: ') +
                                  (m_.get('text') or '')[:150]
                                  for m_ in prev_msgs)[-360:] or '-'
            future_txt = ' | '.join(('ПРОДАВЕЦ: ' if m_.get('side') else 'ПОКУПАТЕЛЬ: ') +
                                    (m_.get('text') or '')[:180]
                                    for m_ in future_msgs) or '-'
            dialog_context = norm(' | '.join(
                ('ПРОДАВЕЦ: ' if m_.get('side') else 'ПОКУПАТЕЛЬ: ') + (m_.get('text') or '')
                for m_ in msgs[max(0, i - 3):i + 3]))[-1000:]
            for k, it in enumerate(items):
                # Смотрим на текст сразу после конкретной суммы. Это помогает отличать
                # «450, 500 много» (приемлемо 450, а не 500) от двух обычных чисел.
                next_it = items[k + 1] if k + 1 < len(items) else None
                tail_end = next_it['start'] if next_it is not None else len(text)
                between_candidates = text[it['end']:tail_end]
                immediate_tail = text[it['end']:it['end'] + 32]
                f_reject_immediate = int(bool(re.match(
                    r'^\s*[,;:—–-]?\s*(?:дорого|дороговато|много|лишнего|перебор|'
                    r'не потяну|не подходит|не вариант|слишком дорого)', immediate_tail, re.I)))
                f_offer_immediate = int(bool(re.search(
                    r'(?:готов\w*|могу предложить|предлагаю|заберу|куплю|возьму|заплачу)\s*$',
                    text[max(0, it['start'] - 45):it['start']], re.I)))
                b_b_txt = (text[max(0, it['start'] - 120):it['start']] + ' [[ ' +
                           text[it['start']:it['end']] + ' ]] ' + text[it['end']:it['end'] + 80] +
                           ' | СЛЕДУЮЩИЕ РЕПЛИКИ: ' + future_txt)
                for v in it['variants']:
                    left = norm(text[max(0, v['start'] - 40):v['start']])
                    right = norm(text[v['end']:v['end'] + 25])
                    val = v.get('val', it['val'])
                    row = dict(
                        di=di, chat_id=cid, vertical=vert, span=v['span'], val=val,
                        loc_id=loc,
                        left=window_text('l', left, 3, reverse=True),
                        right=window_text('r', right, 3),
                        msg=norm(text), prevsel=norm(prev_seller_text), spanN=norm(v['span']),
                        msg_idx=i, n_msgs=len(msgs), explicit=int(it['explicit']),
                        scaled=it['scaled'], in_range=it['in_range'], is_upper=it['is_upper'],
                        is_word=it['is_word'], ref=ref, seller_last=seller_last,
                        buyer_max_before=buyer_max,
                        eq_seller=int(round(val) in seller_vals),
                        n_in_msg=len(items), pos_in_msg=k, msg_len=len(text),
                        span_len=len(v['span']),
                        span_ratio=len(v['span']) / max(1, len(text.strip())),
                        f_prev_ask=prev_ask, f_prev_side=prev_side,
                        msgs_after=len(msgs) - i - 1, n_buyer_msgs=n_buyer,
                        buyer_msg_idx=buyer_msg_idx, buyer_msgs_before=buyer_msgs_before,
                        buyer_msgs_after=buyer_msgs_after, seller_msgs_before=seller_msgs_before,
                        seller_msgs_after=seller_msgs_after,
                        is_last_buyer_msg=int(buyer_msgs_after == 0), context=dialog_context,
                        b_a=prev_txt, b_b=b_b_txt,
                        f_reject_immediate=f_reject_immediate,
                        f_offer_immediate=f_offer_immediate,
                        next_candidate_gap=norm(between_candidates[:50]))
                    row.update({f: v[f] for f in FLAGS})
                    row.update(lex_flags(text, v['start'], v['end']))
                    rows.append(row)
                loc += 1
                buyer_max = max(buyer_max, it['val'])
    cand = pd.DataFrame(rows)
    if cand.empty:
        return cand
    g = cand.groupby('di')
    cand['n_loc'] = g['loc_id'].transform('nunique')
    cand['loc_pos'] = cand['loc_id'] - g['loc_id'].transform('min')
    cand['val_rank'] = g['val'].rank(ascending=False, method='dense')
    cand['is_last'] = (cand['loc_pos'] == cand['n_loc'] - 1).astype(int)
    cand['is_max'] = (cand['val_rank'] == 1).astype(int)
    locs = cand[['di', 'loc_id', 'val']].drop_duplicates(['di', 'loc_id']).sort_values(['di', 'loc_id']).copy()
    locs['buyer_max_after'] = locs.groupby('di')['val'].transform(
        lambda x: x.iloc[::-1].cummax().iloc[::-1].shift(-1).fillna(0))
    locs['n_candidates_after'] = locs.groupby('di').cumcount(ascending=False)
    cand = cand.merge(locs[['di', 'loc_id', 'buyer_max_after', 'n_candidates_after']],
                      on=['di', 'loc_id'], how='left', sort=False)
    cand['r_future'] = np.where(cand.buyer_max_after > 0,
                                cand.val / cand.buyer_max_after.replace(0, np.nan), 0)
    cand['r_ref'] = np.where(cand.ref > 0, cand.val / cand.ref.replace(0, np.nan), 0)
    cand['r_sel'] = np.where(cand.seller_last > 0, cand.val / cand.seller_last.replace(0, np.nan), 0)
    cand['r_prev'] = np.where(cand.buyer_max_before > 0,
                              cand.val / cand.buyer_max_before.replace(0, np.nan), 0)
    cand['lval'] = np.log1p(cand.val)
    for v in VERTICALS:
        cand['vert_' + v] = (cand.vertical == v).astype(int)
    return cand.fillna(0)


DENSE = ['lval', 'r_ref', 'r_sel', 'r_prev', 'ref', 'seller_last', 'explicit', 'scaled',
         'in_range', 'is_upper', 'is_word', 'eq_seller', 'msg_idx', 'n_msgs', 'n_in_msg',
         'pos_in_msg', 'msg_len', 'span_len', 'n_loc', 'loc_pos', 'val_rank', 'is_last',
         'is_max', 'span_ratio', 'f_prev_ask', 'f_prev_side', 'msgs_after', 'n_buyer_msgs',
         'f_q_r', 'left_len', 'buyer_msg_idx', 'buyer_msgs_before', 'buyer_msgs_after',
         'seller_msgs_before', 'seller_msgs_after', 'is_last_buyer_msg',
         'buyer_max_after', 'n_candidates_after', 'r_future',
         'f_reject_immediate', 'f_offer_immediate'] + \
        [k + s for k in RX for s in ('_l', '_r')] + list(FLAGS) + ['vert_' + v for v in VERTICALS]


EMB_DIM = 24
EMB_COLS = [f'{p}{j}' for p in ('el', 'er') for j in range(EMB_DIM)]


def featurize(cand, vecs=None):
    if vecs is None:
        tok = r'(?u)\b\w+\b'
        vecs = {
            'left': TfidfVectorizer(ngram_range=(1, 3), min_df=3, max_features=40000,
                                    token_pattern=tok, sublinear_tf=True),
            'right': TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000,
                                     token_pattern=tok, sublinear_tf=True),
            'msg': TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000,
                                   token_pattern=tok, sublinear_tf=True),
            'prevsel': TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=20000,
                                       token_pattern=tok, sublinear_tf=True),
            'context': TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=35000,
                                       token_pattern=tok, sublinear_tf=True),
            'spanN': TfidfVectorizer(analyzer='char_wb', ngram_range=(1, 4), min_df=2),
        }
        mats = [v.fit_transform(cand[c]) for c, v in vecs.items()]
    else:
        mats = [v.transform(cand[c]) for c, v in vecs.items()]
    cols = (DENSE + [c for c in EMB_COLS if c in cand.columns]
            + [c for c in ('bert_p', 'bert_rel') if c in cand.columns])
    dense = sparse.csr_matrix(cand[cols].values.astype(np.float32))
    return sparse.hstack([dense] + mats).tocsr().astype(np.float32), vecs


# --------------------------------------------------------------------------
# 2. Данные, метрика Stepik (макро-F1 по вертикалям), решение
# --------------------------------------------------------------------------
def load(name):
    df = pd.read_csv(DATA_DIR / name, dtype=str, keep_default_na=False)
    df['msgs'] = df['payload'].map(json.loads)
    return df


def label(cand, df):
    return (cand['span'].values == df['target'].values[cand['di'].values]).astype(int)


def vertical_f1(pred, df):
    pred, y, vert = np.array(pred), df['target'].values, df['vertical'].values
    res = {}
    for v in VERTICALS:
        m = vert == v
        P = (pred[m] != 'NONE').sum()
        T = (y[m] != 'NONE').sum()
        C = ((pred[m] == y[m]) & (pred[m] != 'NONE')).sum()
        res[v] = 2 * C / (P + T) if (P + T) else 0.0
    return res


def macro_f1(pred, df):
    r = vertical_f1(pred, df)
    return float(np.mean(list(r.values()))), r


def missing_targets(cand, df):
    spans = cand.groupby('di')['span'].agg(set) if len(cand) else {}
    return {i for i in range(len(df))
            if df['target'].iloc[i] != 'NONE'
            and df['target'].iloc[i] not in (spans.get(i, set()) if len(cand) else set())}


def coverage_report(cand, df, name):
    miss = missing_targets(cand, df)
    has = (df['target'] != 'NONE').values
    print(f'[{name}] покрытие кандидатами (target != NONE): '
          f'{1 - len(miss) / max(has.sum(), 1):.4f}; доля NONE: {1 - has.mean():.3f}')
    out = df.iloc[sorted(miss)].copy()
    for v in VERTICALS:
        t = ((df.vertical == v) & has).sum()
        mv = (out.vertical == v).sum()
        print(f'    {v}: пропущено {mv} из {t}')
    out['buyer_texts'] = out['msgs'].map(
        lambda ms: ' || '.join(m['text'] for m in ms if not m.get('side')))
    return out[['chat_id', 'vertical', 'target', 'buyer_texts']]


def decide(cand, p, n, thr, rel):
    """Берём кандидатов с p >= порога (на вертикаль) и p >= rel * p_max диалога,
    из них — с наибольшей суммой (rel=0: просто макс. сумма, rel=1: самый вероятный)."""
    pred = ['NONE'] * n
    if not len(cand):
        return pred
    c = cand[['di', 'vertical', 'span', 'val']].copy()
    c['p'] = p
    pmax = c.groupby('di')['p'].transform('max').values
    th = c['vertical'].map(thr).values if isinstance(thr, dict) else thr
    c = c[(c.p.values >= th) & (c.p.values >= rel * pmax - 1e-12)]
    if c.empty:
        return pred
    c = c.sort_values(['di', 'val', 'p'])
    for di, span in c.groupby('di')['span'].last().items():
        pred[di] = span
    return pred


def tune(cand, p, df):
    grid = np.arange(0.05, 0.951, 0.05)
    best = (-1, None, None)
    for rel in (0.0, 0.3, 0.5, 0.7, 1.0):
        table = {v: [] for v in VERTICALS}
        for t in grid:
            r = vertical_f1(decide(cand, p, len(df), t, rel), df)
            for v in VERTICALS:
                table[v].append(r[v])
        thr = {v: float(grid[int(np.argmax(table[v]))]) for v in VERTICALS}
        score = float(np.mean([max(table[v]) for v in VERTICALS]))
        if score > best[0]:
            best = (score, thr, rel)
    return best


# --------------------------------------------------------------------------
# 3. Второй этап: решение «в диалоге есть цена или NONE»
#    Первый этап даёт вероятности кандидатов. Здесь по лучшему кандидату и признакам
#    всего диалога учим модель, верен ли этот кандидат; сумма выдаётся, если вероятность
#    выше порога своей вертикали.
# --------------------------------------------------------------------------
LEXC = [k + s for k in RX for s in ('_l', '_r')]
T1 = (['lval', 'r_ref', 'r_sel', 'explicit', 'is_word', 'eq_seller', 'msg_idx', 'n_msgs',
       'n_buyer_msgs', 'n_loc', 'loc_pos', 'is_last', 'is_max', 'span_ratio', 'f_prev_ask',
       'f_prev_side', 'msgs_after', 'n_in_msg', 'left_len', 'f_q_r', 'val_rank',
       'buyer_msg_idx', 'buyer_msgs_before', 'buyer_msgs_after', 'seller_msgs_before',
       'seller_msgs_after', 'is_last_buyer_msg', 'buyer_max_after', 'n_candidates_after',
       'r_future', 'f_reject_immediate', 'f_offer_immediate']
      + LEXC + list(FLAGS) + ['vert_' + v for v in VERTICALS])
GATE_COLS = (['p1', 'p2', 'gap', 'psum_loc', 'n_p03', 'sum_p'] + T1
             + ['g_' + c for c in LEXC] + ['bert_top', 'bert_max'])
GATE_PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                   verbose=-1, n_jobs=-1)


def gate_table(cand, p, df):
    """По одной строке на диалог с кандидатами: лучший кандидат + признаки диалога."""
    c = cand.assign(p=p).sort_values(['di', 'p', 'val'], ascending=[True, False, False])
    top = c.groupby('di').head(1).set_index('di')
    c = c.merge(top[['loc_id']].rename(columns={'loc_id': 'top_loc'}),
                left_on='di', right_index=True)
    other = c[c.loc_id != c.top_loc].groupby('di')['p'].max()
    same = c[c.loc_id == c.top_loc].groupby('di')['p'].sum()
    agg = pd.DataFrame({'sum_p': c.groupby('di')['p'].sum(),
                        'n_p03': (c['p'] > 0.3).groupby(c['di']).sum()})
    glex = cand.groupby('di')[LEXC].max().add_prefix('g_')
    D = top[T1 + ['span', 'vertical']].copy()
    D['p1'] = top['p']
    D['p2'] = other.reindex(D.index).fillna(0)
    D['gap'] = D['p1'] - D['p2']
    D['psum_loc'] = same.reindex(D.index)
    D = D.join(agg).join(glex)
    if 'bert_p' in cand.columns:
        D['bert_top'] = top['bert_p']
        D['bert_max'] = cand.groupby('di')['bert_p'].max()
    else:
        D['bert_top'] = 0.0
        D['bert_max'] = 0.0
    if 'target' in df.columns:
        D['y2'] = (D['span'].values == df['target'].values[D.index.values]).astype(int)
    return D


def gate_matrix(D):
    return D[GATE_COLS].values.astype(np.float32)


def gate_cv(D):
    X, y = gate_matrix(D), D['y2'].values
    out = np.zeros(len(D))
    for a, b in KFold(5, shuffle=True, random_state=0).split(X):
        mdl = lgb.LGBMClassifier(**GATE_PARAMS).fit(X[a], y[a])
        out[b] = mdl.predict_proba(X[b])[:, 1]
    return out


def decide_gate(D, gate, n, thr):
    pred = ['NONE'] * n
    ok = gate >= D['vertical'].map(thr).values
    for di, sp in zip(D.index.values[ok], D['span'].values[ok]):
        pred[di] = sp
    return pred


def tune_gate(D, gate, df):
    grid = np.arange(0.05, 0.951, 0.025)
    table = {v: [] for v in VERTICALS}
    for t in grid:
        r = vertical_f1(decide_gate(D, gate, len(df), {v: t for v in VERTICALS}), df)
        for v in VERTICALS:
            table[v].append(r[v])
    return {v: float(grid[int(np.argmax(table[v]))]) for v in VERTICALS}


# --------------------------------------------------------------------------
# 4. Эмбеддинги фрагментов вокруг суммы (rubert-tiny2, без дообучения).
#    Нужны: pip install torch transformers. Если не получилось — скрипт работает без них.
# --------------------------------------------------------------------------
EMB_MODEL = 'cointegrated/rubert-tiny2'
USE_EMB = True


def load_embedder():
    try:
        import torch
        from transformers import AutoTokenizer, AutoModel
        tok = AutoTokenizer.from_pretrained(EMB_MODEL)
        mdl = AutoModel.from_pretrained(EMB_MODEL).eval()
        mps = getattr(torch.backends, 'mps', None)
        dev = 'mps' if (mps is not None and mps.is_available()) else 'cpu'
        mdl.to(dev)
    except Exception as e:
        print(f'эмбеддинги отключены ({type(e).__name__}: {str(e)[:150]})')
        return None

    def encode(strings, bs=128):
        out = []
        with torch.no_grad():
            for i in range(0, len(strings), bs):
                t = tok(strings[i:i + bs], padding=True, truncation=True, max_length=40,
                        return_tensors='pt').to(dev)
                h = mdl(**t).last_hidden_state
                m = t['attention_mask'].unsqueeze(-1).float()
                e = torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=1)
                out.append(e.cpu().numpy())
        return np.vstack(out)
    return encode


def build_emb_map(frames, encode):
    frames = [f for f in frames if len(f)]
    cur = {s for f in frames for c in ('lc_txt', 'rc_txt') for s in f[c].unique()}
    cache_path = OUT_DIR / 'emb_cache.pkl'
    cache = {}
    if cache_path.exists():
        try:
            with open(cache_path, 'rb') as fh:
                cache = pickle.load(fh)
        except Exception:
            cache = {}
    need = sorted(cur - set(cache), key=len)
    if need:
        print(f'считаем эмбеддинги для {len(need)} фрагментов (один раз, потом из кэша)...')
        E = encode(need)
        cache.update(zip(need, E))
        with open(cache_path, 'wb') as fh:
            pickle.dump(cache, fh)
    keys = sorted(cur)
    M = np.vstack([cache[k] for k in keys])
    Z = PCA(max(1, min(EMB_DIM, len(keys) - 1, M.shape[1])), random_state=0).fit_transform(M)
    if Z.shape[1] < EMB_DIM:  # защита для совсем маленьких данных
        Z = np.hstack([Z, np.zeros((len(Z), EMB_DIM - Z.shape[1]))])
    return dict(zip(keys, Z.astype(np.float32)))


def attach_emb(cand, emap):
    if not len(cand):
        return cand
    parts = [cand]
    for col, pre in (('lc_txt', 'el'), ('rc_txt', 'er')):
        M = np.vstack([emap[s] for s in cand[col].values])
        parts.append(pd.DataFrame(M, index=cand.index,
                                  columns=[f'{pre}{j}' for j in range(EMB_DIM)]))
    return pd.concat(parts, axis=1)


# --------------------------------------------------------------------------
# 5. Дообучение rubert-tiny2 как классификатора «это цена покупателя».
#    Вход: две предыдущие реплики + реплика с суммой, выделенной [[ ]].
#    Вероятности для train+val считаются «вне фолда» (модель не видела этот диалог),
#    для test — моделью на всех данных. Результат кэшируется в bert_*.npy.
#    Если что-то не работает, этап пропускается и скрипт работает без него.
# --------------------------------------------------------------------------
USE_BERT = True
BERT_FOLDS = 4
BERT_EPOCHS = 3
BERT_BS = 32
BERT_LR = 1e-4
BERT_MAXLEN = 160


def loc_table(cand, y=None):
    c = cand[['chat_id', 'loc_id', 'b_a', 'b_b']].copy()
    if y is not None:
        c['y'] = y
    g = c.groupby(['chat_id', 'loc_id'], sort=False)
    t = g[['b_a', 'b_b']].first()
    if y is not None:
        t['y'] = g['y'].max()
    return t.reset_index()


def _bert_run(trn, hold, tag, dev, epochs=None):
    import time
    import torch
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                              get_linear_schedule_with_warmup)
    epochs = epochs or BERT_EPOCHS
    torch.manual_seed(0)
    rng = np.random.RandomState(0)
    tok = AutoTokenizer.from_pretrained(EMB_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(EMB_MODEL, num_labels=1).to(dev)
    A, B = trn['b_a'].tolist(), trn['b_b'].tolist()
    Y = trn['y'].values.astype(np.float32)
    n = len(A)
    total = ((n + BERT_BS - 1) // BERT_BS) * epochs
    opt = torch.optim.AdamW(model.parameters(), lr=BERT_LR, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    lossf = torch.nn.BCEWithLogitsLoss()
    model.train()
    t0, step = time.time(), 0
    for ep in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, BERT_BS):
            idx = perm[i:i + BERT_BS]
            t = tok([A[j] for j in idx], [B[j] for j in idx], truncation=True,
                    max_length=BERT_MAXLEN, padding=True, return_tensors='pt').to(dev)
            loss = lossf(model(**t).logits[:, 0], torch.tensor(Y[idx]).to(dev))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            opt.zero_grad()
            step += 1
            if tag != 'smoke' and (step == 20 or step % 200 == 0):
                el = time.time() - t0
                print(f'  BERT {tag}: шаг {step}/{total}, loss {loss.item():.3f}, '
                      f'прошло {el / 60:.1f} мин, осталось ~{el / step * (total - step) / 60:.1f} мин',
                      flush=True)
    model.eval()
    Ah, Bh = hold['b_a'].tolist(), hold['b_b'].tolist()
    order = np.argsort([len(a) + len(b) for a, b in zip(Ah, Bh)])
    out = np.zeros(len(Ah), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(order), 256):
            idx = order[i:i + 256]
            t = tok([Ah[j] for j in idx], [Bh[j] for j in idx], truncation=True,
                    max_length=BERT_MAXLEN, padding=True, return_tensors='pt').to(dev)
            out[idx] = torch.sigmoid(model(**t).logits[:, 0]).cpu().numpy()
    return out


def bert_pick_device(lab):
    """Быстрая проверка на 64 примерах: находим устройство, на котором всё работает."""
    try:
        import torch
        import transformers  # noqa: F401
    except Exception as e:
        print(f'BERT-этап отключён ({type(e).__name__}: {str(e)[:100]})')
        return None
    mps = getattr(torch.backends, 'mps', None)
    devs = (['mps'] if (mps is not None and mps.is_available()) else []) + ['cpu']
    small = lab.head(64)
    for dev in devs:
        try:
            _bert_run(small, small, 'smoke', dev, epochs=1)
            print(f'BERT: устройство {dev}')
            return dev
        except Exception as e:
            print(f'BERT на {dev} не заработал ({type(e).__name__}: {str(e)[:120]})')
    return None


def cached_bert(tag, trn, hold, dev):
    path = OUT_DIR / f'bert_v11_offerctx_{tag}_e{BERT_EPOCHS}_n{len(trn)}_L{BERT_MAXLEN}.npy'
    if path.exists():
        arr = np.load(path)
        if len(arr) == len(hold):
            print(f'  BERT {tag}: взято из кэша')
            return arr
    arr = _bert_run(trn, hold, tag, dev)
    np.save(path, arr)
    return arr


def bert_stage(ctr, cva, cte, ytr, yva):
    if not (len(ctr) and len(cva)):
        return None
    lab = pd.concat([loc_table(ctr, ytr), loc_table(cva, yva)], ignore_index=True)
    dev = bert_pick_device(lab)
    if dev is None:
        return None
    te = loc_table(cte) if len(cte) else None
    ids = sorted(lab['chat_id'].unique())
    fold_of = dict(zip(ids, np.random.RandomState(0).randint(0, BERT_FOLDS, len(ids))))
    lab['fold'] = lab['chat_id'].map(fold_of).values
    print(f'BERT: {len(lab)} примеров, {BERT_FOLDS} фолда по {BERT_EPOCHS} эпохи + финальная модель')
    pmap = {}
    try:
        for k in range(BERT_FOLDS):
            trn, hold = lab[lab['fold'] != k], lab[lab['fold'] == k]
            p = cached_bert(f'fold{k}', trn, hold, dev)
            pmap.update(zip(zip(hold['chat_id'], hold['loc_id']), p))
        if te is not None:
            p = cached_bert('test', lab, te, dev)
            pmap.update(zip(zip(te['chat_id'], te['loc_id']), p))
    except Exception as e:
        print(f'BERT-этап прерван ({type(e).__name__}: {str(e)[:150]}); продолжаем без него')
        return None
    return pmap


def attach_bert(cand, pmap):
    if not len(cand):
        return cand
    cand = cand.copy()
    cand['bert_p'] = [pmap.get(k, 0.0) for k in zip(cand['chat_id'], cand['loc_id'])]
    cand['bert_rel'] = cand['bert_p'] / (cand.groupby('di')['bert_p'].transform('max') + 1e-9)
    return cand


def show(tag, m, per_v):
    print(f'{tag}: macro-F1 {m:.4f}  (' +
          ', '.join(f'{v}={x:.3f}' for v, x in per_v.items()) + ')')


PARAMS = dict(n_estimators=2000, learning_rate=0.05, num_leaves=31, min_child_samples=10,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0,
              verbose=-1, n_jobs=-1)


def main():
    print('=== AVITO NLP v11: offer/reference context ===', flush=True)
    train, val, test = load('train.csv'), load('val.csv'), load('test.csv')
    print('строим кандидатов...')
    ctr, cva, cte = build_candidates(train), build_candidates(val), build_candidates(test)
    emap = None
    if USE_EMB:
        encode = load_embedder()
        if encode is not None:
            emap = build_emb_map([ctr, cva, cte], encode)
            ctr, cva, cte = (attach_emb(f, emap) for f in (ctr, cva, cte))
            print('эмбеддинги подключены')
    pmap = None
    if USE_BERT:
        pmap = bert_stage(ctr, cva, cte, label(ctr, train), label(cva, val))
        if pmap is not None:
            ctr, cva, cte = (attach_bert(f, pmap) for f in (ctr, cva, cte))
            print('BERT-признак подключён')
    coverage_report(ctr, train, 'train')
    coverage_report(cva, val, 'val')

    # шаг 1: train -> val (число деревьев и сравнение с прошлыми версиями)
    ytr, yva = label(ctr, train), label(cva, val)
    keep = ~ctr['di'].isin(missing_targets(ctr, train)).values
    Xtr, vecs = featurize(ctr)
    Xva, _ = featurize(cva, vecs)
    model = lgb.LGBMClassifier(**PARAMS)
    model.fit(Xtr[keep], ytr[keep], eval_set=[(Xva, yva)],
              callbacks=[lgb.early_stopping(100, verbose=False)])
    best_iter = int(model.best_iteration_ or PARAMS['n_estimators'])
    pva = model.predict_proba(Xva)[:, 1]
    _, thr_v, rel_v = tune(cva, pva, val)
    m, per_v = macro_f1(decide(cva, pva, len(val), thr_v, rel_v), val)
    show('VAL (пороги подобраны на самом val; диагностическая метрика)', m, per_v)
    print(f'деревьев: {best_iter}')

    # шаг 2: кросс-валидация по train+val -> устойчивые пороги
    full = pd.concat([train, val], ignore_index=True)
    cfull = build_candidates(full)
    if emap is not None:
        cfull = attach_emb(cfull, emap)
    if pmap is not None:
        cfull = attach_bert(cfull, pmap)
    yfull = label(cfull, full)
    keep_f = ~cfull['di'].isin(missing_targets(cfull, full)).values
    coverage_report(cfull, full, 'train+val').to_csv(OUT_DIR / 'coverage_misses.csv', index=False)
    Xf, vecs_f = featurize(cfull)
    oof = np.zeros(len(cfull))
    for k, (a, b) in enumerate(GroupKFold(FOLDS).split(Xf, yfull, cfull['di'].values)):
        a = a[keep_f[a]]
        mdl = lgb.LGBMClassifier(**dict(PARAMS, n_estimators=best_iter))
        mdl.fit(Xf[a], yfull[a])
        oof[b] = mdl.predict_proba(Xf[b])[:, 1]
        print(f'  фолд {k + 1}/{FOLDS} готов')
    _, thr, rel = tune(cfull, oof, full)
    pred_oof = decide(cfull, oof, len(full), thr, rel)
    m, per_v = macro_f1(pred_oof, full)
    show('CV по train+val (честная оценка; главный критерий)', m, per_v)
    print(f'rel={rel}, пороги={thr}')
    D = gate_table(cfull, oof, full)
    use2 = False
    if D['y2'].nunique() > 1:
        gate_oof = gate_cv(D)
        thr2 = tune_gate(D, gate_oof, full)
        pred2 = decide_gate(D, gate_oof, len(full), thr2)
        m2, per_v2 = macro_f1(pred2, full)
        show('CV, второй этап (решение «есть цена / нет»)', m2, per_v2)
        use2 = m2 > m
        print('итог: используем', 'второй этап' if use2 else 'порог первого этапа',
              f'(пороги второго этапа: {thr2})')
        if use2:
            pred_oof = pred2
    err = full.assign(pred=pred_oof)
    err = err[err['pred'] != err['target']].copy()
    err['buyer_texts'] = err['msgs'].map(
        lambda ms: ' || '.join(m_['text'] for m_ in ms if not m_.get('side')))
    err[['chat_id', 'vertical', 'target', 'pred', 'buyer_texts']].to_csv(
        OUT_DIR / 'oof_errors.csv', index=False)

    # шаг 3: финальная модель на train+val -> test
    pte = np.array([])
    if len(cte):
        Xte, _ = featurize(cte, vecs_f)
        ps = []
        for seed in range(3):  # усредняем три запуска с разным случайным подбором
            mdl = lgb.LGBMClassifier(**dict(PARAMS, n_estimators=int(best_iter * 1.1) + 1,
                                            random_state=seed))
            ps.append(mdl.fit(Xf[keep_f], yfull[keep_f]).predict_proba(Xte)[:, 1])
        pte = np.mean(ps, axis=0)
    if use2 and len(cte):
        gate_model = lgb.LGBMClassifier(**GATE_PARAMS).fit(gate_matrix(D), D['y2'].values)
        Dte = gate_table(cte, pte, test)
        pred_te = decide_gate(Dte, gate_model.predict_proba(gate_matrix(Dte))[:, 1],
                              len(test), thr2)
    else:
        pred_te = decide(cte, pte, len(test), thr, rel)
    ans = pd.DataFrame({'chat_id': test['chat_id'].astype(str), 'target_price': pred_te})
    assert ans['chat_id'].is_unique and (ans['target_price'] != '').all()
    ans.to_csv(OUT_DIR / 'answer.csv', index=False, encoding='utf-8',
               quoting=csv.QUOTE_MINIMAL)
    print(f'готово: answer.csv ({len(ans)} строк; с ценой: {(ans.target_price != "NONE").sum()})')


if __name__ == '__main__':
    main()