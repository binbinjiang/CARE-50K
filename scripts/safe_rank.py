"""Promote the adapter's first choice only within the existing top three."""
def reorder(original, adapted):
    result = dict(original)
    if not adapted['answer']:
        return result
    top = original['answer'][:3]
    best = adapted['answer'][0]
    if best in top:
        index = top.index(best)
        for field in ('answer','prob'):
            items = original[field].copy()
            items.insert(0,items.pop(index))
            result[field] = items
    return result

