"""Découpage des time_id en train, validation et test."""

import random


def split_time_ids(time_ids, val_fraction, test_fraction, seed):
    """Répartit les time_id au hasard en trois ensembles sans élément commun.

    Entrée : time_ids, qui peut contenir des répétitions (un même time_id
             apparaît une fois par action), les deux parts (ex. 0.15) et la graine.
    Sortie : trois `set` Python, dans l'ordre train, validation, test.
    """
    time_set = set(time_ids)
    val_num = val_fraction*len(time_set)
    test_num = test_fraction * len(time_set)
    generateur = random.Random(seed)

    val_set = set(generateur.sample(sorted(time_set),round(val_num )))

    intermediaire = time_set-val_set

    test_set = set(generateur.sample(sorted(intermediaire),round(test_num )))
    train_set= intermediaire - test_set

    return train_set, val_set, test_set


