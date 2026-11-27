"""The documented two-class perception proxy groups riders with vehicles."""
def perception_class(kind):
    return 1 if str(kind).lower() in ('pedestrian','person','human') else 0
