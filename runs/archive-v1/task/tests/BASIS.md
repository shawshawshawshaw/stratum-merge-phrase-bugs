# 隐藏测试依据表

`hidden/test_hidden.py` 有 14 条测试，共 190 个情形；一条测试里任一情形失败即该条失败。下表引文逐字取自 `docs/CONTRACT.md`（由脚本核对，忽略反引号和加粗）。
每个情形旁的注释另外写明它依据的章节号与原句。期望值由 `hidden/model.py` 算出：**它只凭契约写成，编写时没有读过参考实现，与参考解不共享代码**。

题面依据：“every statement in it must hold for all sequences of calls, not only for the samples above.”

测试不依赖文件名、段名、文件个数或字节布局；凡契约允许的不同做法（`searcher()` 是否 flush、空段何时消失、写盘推迟到提交）都不判错。

| 测试 | 情形数 | 契约依据（§章节） | 题面对应 |
|---|---|---|---|
| `test_01_deletes_during_merge` | 14 | §6 “any other call may come between them”；§6 “with the live count that the old ones had together at this moment”；§1 “A removed document leaves no trace” | 题面现象 1 |
| `test_02_numbers_during_merge` | 13 | §6 “any other call may come between them”；§2 “sets the number of a Number field, or removes it if value is None”；§1 “not on flushes, merges, commits or reopening” | 题面“an updated number that turns into the old one” |
| `test_03_value_gaps_and_positions` | 14 | §3 “has the position of the last token before it, plus 1, plus the gap of the field”；§3 “A value without tokens has no effect on positions”；§3 “they take positions, also at the start and the end of a value”；§4 “stopwords are dropped, but the other tokens keep their positions” | 题面现象 2 |
| `test_04_lengths_and_statistics` | 12 | §3 “is the number of positions at which it has a term”；§3 “it cannot be there twice”；§5 “with all counts taken over the documents of the state”；§5 “idf(t) · norm(f, L)” | 题面“ranked differently on two machines” |
| `test_05_phrases` | 17 | §4 “Two phrase terms that are the same term must get different positions”；§4 “its largest shift minus its smallest shift is at most slop”；§5 “the number of different values that the smallest shift takes over all placements that fit” | 第 1 条要求（整份契约） |
| `test_06_order_and_paging` | 10 | §5 “by descending score; equal scores in insertion order”；§5 “documents without a number last in both directions; equal ones in insertion order in both directions”；§5 “the result starts behind that hit”；§5 “The score of a document is round(weight, 6)” | 题面“ranked differently on two machines” |
| `test_07_buffer_and_replacement` | 9 | §1 “put for an existing key removes the old document and adds the new one at the end”；§6 “so does a put when the buffer reaches buffer_docs documents”；§5 “Fields without a value are left out” | 第 1 条要求（整份契约） |
| `test_08_searchers_are_pictures` | 13 | §8 “a picture of the state at the moment it was opened; nothing changes it afterwards”；§2 “The index does not share mutable objects with the caller” | 题面“an open searcher whose results change” |
| `test_09_facets_and_copies` | 16 | §5 “A document counts once per value”；§5 “copies included”；§3 “its own values in order, followed by the values copied from every field”；§3 “Only a source's own values are copied” | 第 1 条要求（整份契约） |
| `test_10_commits_and_crashes` | 24 | §7 “Later calls do not change what it captured”；§7 “holds the last commit and all held ones, complete”；§7 “returns to the state of the last commit”；§7 “greater than that of any commit in the directory” | 题面“cannot be opened after a crash, or not all of it” |
| `test_11_failed_calls_change_nothing` | 22 | §1 “If a call raises one of the errors of api.py, the index is as it was before the call”；§7 “if it fails, no commit is pending”；§6 “It can be repeated after a StorageError”；§4 “regardless of what the index contains” | 题面“trouble that starts after the disk was full” |
| `test_12_files_and_holds` | 13 | §7 “every file in the directory is needed”；§7 “commits that are neither the last one nor held are gone from the directory”；§7 “Files left over from a crash or a failure do no harm” | 第 1 条要求（整份契约） |
| `test_13_cost` | 12 | §7 “do not read files”；§7 “do not write any”；§7 “A commit does not write a segment again that is already in a file”；§7 “Work on a phrase grows no faster than in proportion” | 第 1 条要求（整份契约） |
| `test_14_random_programs` | 1 | §1 “It does not depend on anything else” | 整份契约：随机生成的调用序列逐步与独立模型比较 |

## 情形清单

- `test_01_deletes_during_merge`：`delete-before_run`、`delete-after_run`、`replace-before_run`、`replace-after_run`、`delete_where-before_run`、`delete_where-after_run`、`delete_all_merged-before_run`、`delete_all_merged-after_run`、`delete_put_again-before_run`、`delete_elsewhere-after_run`、`replace_twice-after_run`、`two_merges_reversed`、`merge_chain`、`abort_after_deletes`
- `test_02_numbers_during_merge`：`set_new`、`set_none`、`set_where_none`、`set_again`、`set_then_delete`、`set_then_replace`、`set_then_delete_where`、`set_none-before_run`、`set_where_none-before_run`、`set_again-before_run`、`aborted`、`chain`、`buffered`
- `test_03_value_gaps_and_positions`：`gap0`、`gap3`、`gap100`、`empty_value`、`punctuation_value`、`stopword_only_value`、`stopwords_around_gap`、`inside_a_value`、`stopword_at_value_end`、`first_value_empty`、`unicode`、`empty_keyword`、`stopword_first_in_query`、`stopword_hole_missing`
- `test_04_lengths_and_statistics`：`length_zero_not_counted`、`stopwords_and_gaps`、`synonyms_no_length`、`synonyms_as_they_are`、`keyword_lengths`、`only_the_sum_is_rounded`、`bool_weights`、`numbers_change_no_score`、`deleted-merged`、`replaced-buffer`、`replaced-reopened`、`deleted_where-flushed`
- `test_05_phrases`：`same_term_exact`、`same_term_either_way`、`same_term_one_position`、`same_term_run`、`mixed_repeat`、`swapped`、`reversed_three`、`twice_sloppy`、`distance`、`synonym_in_document`、`synonym_not_in_query`、`synonym_same_position`、`synonym_twice_one_position`、`synonym_is_one_term`、`only_stopwords`、`punctuation_and_case`、`keyword`
- `test_06_order_and_paging`：`ties`、`paging_by_score`、`paging_asc`、`paging_desc`、`numbers_sorted`、`range_bounds`、`rounding_ties`、`uneven_segments_0`、`uneven_segments_1`、`uneven_segments_2`
- `test_07_buffer_and_replacement`：`replace_in_buffer-3`、`replace_flushed-1`、`replace_flushed-1000`、`delete_and_put-2`、`delete_where-3`、`flush_at_limit_4`、`lost`、`odd_documents`、`numbers`
- `test_08_searchers_are_pictures`：`put`、`replace`、`delete`、`set_number`、`delete_all`、`merge`、`commit_and_collect`、`rollback`、`reopen`、`several`、`paging_after_changes`、`shared_objects`、`changed_before_and_after`
- `test_09_facets_and_copies`：`once_per_document`、`copies`、`text_copy`、`no_zeros`、`with_queries`、`errors`、`several_targets`、`copies_count`、`copy_order`、`no_transitive_copy`、`mutual_copy`、`text_to_keyword`、`keyword_to_text`、`target_analysis_not_source`、`own_values_first`、`empty_value_copy`
- `test_10_commits_and_crashes`：`captured_put`、`captured_replace`、`captured_delete`、`captured_delete_where`、`captured_set_number`、`captured_merges`、`commit_between_run_and_finish`、`rollback_ends_merge`、`prepare_finish_publish`、`held_then_merge`、`numbers_between_run_and_finish`、`numbers_prepare_publish`、`numbers_rollback`、`commit_errors`、`cancel`、`rollback_drops_pending`、`holds`、`reopen_old`、`unknown_generation`、`create_is_durable`、`crash_anywhere`、`crash_anywhere_held`、`crash_anywhere_merging`、`crash_publishing_after_old`
- `test_11_failed_calls_change_nothing`：`put_flushing-idle`、`put_flushing-merging`、`flush-idle`、`searcher-idle`、`searcher-merging`、`delete_where-idle`、`delete_where-merging`、`prepare_commit-idle`、`publish-idle`、`commit-idle`、`rollback-idle`、`merge_run-merging`、`publish_then_cancel`、`maybe_merge_many`、`create`、`open`、`bad_documents`、`bad_numbers`、`bad_queries`、`bad_queries_empty`、`bad_merges`、`bad_commits`
- `test_12_files_and_holds`：`plain`、`numbers_and_deletes`、`merged`、`emptied`、`aborted_merge`、`rolled_back`、`cancelled`、`run_before_abort_after_prepare`、`failed_prepare`、`failed_run`、`after_crash`、`held`、`reopen_drops_holds`
- `test_13_cost`：`no_reads`、`no_writes_run`、`commit_one_segment`、`commit_ten_segments_set`、`commit_many_segments`、`not_written_again_flushed`、`phrase_cycle`、`phrase_same_term`、`phrase_same_term_sloppy`、`phrase_never`、`phrase_synonyms`、`phrase_many_values`
