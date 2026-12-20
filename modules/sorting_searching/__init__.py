"""Sorting & searching -- Module 1/8 of Algorithms Encyclopedia + Benchmark Lab."""

from .sorting import (  # noqa: F401
    bubble_sort, insertion_sort, selection_sort, merge_sort,
    merge_sort_bottom_up, quick_sort_recursive, quick_sort_iterative,
    heap_sort, counting_sort, radix_sort, bucket_sort, shell_sort,
    timsort_like, is_sorted,
)
from .searching import (  # noqa: F401
    linear_search, linear_search_all, binary_search, lower_bound,
    upper_bound, find_first, find_last, count_occurrences, range_query,
    exponential_search, interpolation_search, ternary_search,
    ternary_search_max, jump_search, fibonacci_search,
)
