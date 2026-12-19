"""Translate grouping diagnostics from internal category codes to original labels."""


def grouping_result(labels, counts, partition, merges, **details):
    def names(group):
        return [labels[code] for code in group]

    mapping = {
        labels[code]: group_id
        for group_id, group in enumerate(partition)
        for code in group
    }
    selected_count = len(partition)
    report = dict(
        category_counts=dict(zip(labels, map(int, counts))),
        groups=[names(group) for group in partition],
        selected_group_count=selected_count,
        merges=[
            dict(
                left=names(left),
                right=names(right),
                cost=float(cost),
                group_count_after=len(labels) - step,
                in_selected_partition=len(labels) - step >= selected_count,
            )
            for step, (left, right, cost) in enumerate(merges, 1)
        ],
        **details,
    )
    return mapping, report
