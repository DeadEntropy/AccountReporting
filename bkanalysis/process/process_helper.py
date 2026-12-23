import datetime
import difflib
import re


def get_adjusted_month(dt):
    if dt.day > 20:
        if dt.month < 12:
            return dt.month + 1
        return 1
    return dt.month


def get_adjusted_year(dt):
    if dt.day > 20 and dt.month == 12:
        return dt.year + 1
    return dt.year


def get_fiscal_year(dt):
    # the UK fiscal year runs from 6 April to 5 April
    if dt < datetime.datetime(dt.year, 4, 6):
        return dt.year - 1
    return dt.year


def get_year_to_date(dt):
    return int((datetime.date.today() - dt.date()).days / 365.25)


def _confirm_similar_existing_value(value, mapping):
    """offer to reuse an already existing mapping value that is very similar to the input"""
    suggested_values = difflib.get_close_matches(value.upper(), [str(x) for x in mapping.values()], 1)
    if len(suggested_values) > 0 and suggested_values.count(value) == 0:
        replace = input(f'this is similar to already existing value: "{suggested_values[0]}", ' f"use that instead? (y/n)")
        if replace.upper() == "Y":
            return suggested_values[0]
    return value


def get_missing_map(memo, mapping):
    if memo == "" or memo == "000001":
        return ""
    suggested_keys = difflib.get_close_matches(memo, [str(k) for k in mapping.keys()])
    suggestions = list(set([mapping[x] for x in suggested_keys]))
    if len(suggestions) > 0:
        value = input(
            f'Please enter the mapping for "{memo}". Suggestions:\n {suggestions}\n ' f"Enter the Index of the suggestion if relevant:"
        ).upper()
        try:
            index = int(value)
            if index < 1 or index > len(suggestions):
                raise IndexError(f"there are only {len(suggestions)} choice(s), but you selected choice {index}.")
            value = suggestions[index - 1]
        except ValueError:
            value = _confirm_similar_existing_value(value, mapping)
        except IndexError as e:
            print(f"\nIndexError: {e}")
            return get_missing_map(memo, mapping)
    else:
        value = input(f'Please enter the mapping for "{memo}:').upper()
        value = _confirm_similar_existing_value(value, mapping)

    if value.strip() == "":  # skipped (Enter, or Esc in VS Code): nothing to save
        return ""

    mapping[memo] = value
    return value.strip().upper()


def get_missing_type(memo, mapping_a, mapping_b):
    suggested_keys = difflib.get_close_matches(memo, list(mapping_a.keys()))
    suggestions = [f"{x}: {mapping_a[x]}, {mapping_b[x]}" for x in suggested_keys]
    t = input(f"Please Enter a type and subtype (space-separated) to associate to {memo}\nSuggestions: {suggestions}:")

    try:
        index = int(t)
        mapping_a[memo] = mapping_a[suggested_keys[index - 1]]
        mapping_b[memo] = mapping_b[suggested_keys[index - 1]]
        return mapping_a[suggested_keys[index - 1]], mapping_b[suggested_keys[index - 1]]
    except ValueError:
        pass

    t = t.strip().upper()
    if t == "":  # skipped: nothing to save
        return "", ""

    if " " not in t:
        mapping_a[memo] = t
        mapping_b[memo] = ""
        return t, ""

    type_part, subtype_part = t.split(" ", 1)
    mapping_a[memo] = type_part
    mapping_b[memo] = subtype_part

    return type_part, subtype_part


# A memo's stable key: the memo without the parts that change from one transaction to the next, so that every payment
# to the same payee shares one key. Removed: any "ATM WITHDRAWAL ..." detail (machine number, date, time), ACH
# originator IDs ("WEB ID: 1800948598", "PPD ID: ..."), Stripe-style "ST-..." codes, and every word of 6 or more
# characters that contains a digit (Zelle references "JPM99D5VCA72", payment, ticket and booking numbers), phone
# numbers ("866-576-1039"), dates ("09/29", "01/05/24", "09-29"), dashed order numbers ("25-11728-88275") and every
# number standing on its own (store numbers "PUBLIX 1469", "#6322", a card's last 4 digits: payments to two cards that
# map to different accounts then share a key, which is ambiguous and never used). "&AMP;" is read as "&". Amazon
# glues its reference onto the service's name ("AMAZON PRIMEMN09U", "AMAZON GROCEO98DD5MQ3"): the name is kept
# ("AMAZON PRIME"), so that Prime stays apart from plain Amazon purchases.
_KEY_ATM = re.compile(r"^ATM WITHDRAWAL\b.*")
_KEY_AMAZON_GLUED = re.compile(r"\bAMAZON (PRIME|GROCE|TIPS)\w*")
_KEY_REFERENCES = re.compile(r"\b(?:WEB|PPD|CCD) ID: ?\S+|\bST-\w+|\b(?=\w*\d)\w{6,}\b")
_KEY_PHONE = re.compile(r"\b\d{3}-\d{3}-\d{4}\b")
_KEY_DATE = re.compile(r"\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b")
_KEY_DASHED_NUMBER = re.compile(r"\b\d+(?:-\d+)+\b")
_KEY_NUMBER = re.compile(r"(?<![\w-])\d+(?![\w-])")  # on its own: not part of "7-ELEVEN" or "A1"


def memo_key(memo):
    """the memo's stable key (see above), upper case; "" for a memo that is nothing but references"""
    if not isinstance(memo, str):
        return ""
    key = _KEY_ATM.sub("ATM WITHDRAWAL", memo.strip().upper().replace("&AMP;", "&"))
    key = _KEY_AMAZON_GLUED.sub(r"AMAZON \1", key)
    # dashed numbers before dates, or "12-34-56789" would lose "12-34" as a date and keep "-56789"
    for pattern in (_KEY_PHONE, _KEY_DASHED_NUMBER, _KEY_DATE, _KEY_REFERENCES):
        key = pattern.sub(" ", key)
    key = re.sub(r"[#:]", " ", key)
    key = _KEY_NUMBER.sub(" ", key)
    return re.sub(" +", " ", key).strip()


def learn_key_mapping(rows):
    """from the memo mapping rows ((memo, mapped) pairs, or a {memo: mapped} dict), the mapping by stable key
    {key: mapped} for every key whose memos all map to the same value, and the set of keys whose memos disagree (never
    used). Give the rows themselves when the same memo may appear twice: two rows that disagree make its key
    ambiguous."""
    if hasattr(rows, "items"):
        rows = rows.items()
    values = {}
    for memo, mapped in rows:
        key = memo_key(memo)
        if key and isinstance(mapped, str):
            values.setdefault(key, set()).add(mapped.strip().upper())
    agreed = {key: next(iter(v)) for key, v in values.items() if len(v) == 1}
    ambiguous = {key for key, v in values.items() if len(v) > 1}
    return agreed, ambiguous
