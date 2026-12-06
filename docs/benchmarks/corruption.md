# Corruption test

Every known model mistake applied to every reference call of the benchmark, through the same pipeline a model's call takes. Each corrupted call must give the clean call's result or fail with a typed reason; anything else is a defect.

1081 corrupted calls over 184 reference calls (41 tools), mode `pr`: **0 different verified results**, 0 untyped failures; 1068 recovered without a model call (98.8%), 13 diagnosed.

| Operator | Applied | Same | Same after cleaning | Diagnosed | Untyped | Different |
| --- | --- | --- | --- | --- | --- | --- |
| derivative:joined | 3 | 3 | 0 | 0 | 0 | 0 |
| derivative:latex_letter_run | 6 | 0 | 0 | 6 | 0 | 0 |
| derivative:leibniz | 3 | 0 | 0 | 3 | 0 | 0 |
| derivative:spaced | 3 | 3 | 0 | 0 | 0 | 0 |
| derivative:upper | 3 | 3 | 0 | 0 | 0 | 0 |
| names:latex_greek | 10 | 0 | 10 | 0 | 0 | 0 |
| shape:assignment_prefix | 23 | 0 | 23 | 0 | 0 | 0 |
| shape:flat_entries | 1 | 0 | 1 | 0 | 0 | 0 |
| shape:formula_alias | 115 | 0 | 115 | 0 | 0 | 0 |
| shape:json_as_string | 104 | 0 | 102 | 2 | 0 | 0 |
| shape:kind_wrapped | 9 | 0 | 9 | 0 | 0 | 0 |
| shape:list_as_string | 44 | 0 | 42 | 2 | 0 | 0 |
| shape:number_as_string | 5 | 5 | 0 | 0 | 0 | 0 |
| shape:redundant_size | 1 | 0 | 1 | 0 | 0 | 0 |
| syntax:braced_exponent | 3 | 3 | 0 | 0 | 0 | 0 |
| transport:code_fence | 153 | 0 | 153 | 0 | 0 | 0 |
| transport:dollar_wrapper | 153 | 0 | 153 | 0 | 0 | 0 |
| transport:doubled_backslash | 111 | 0 | 111 | 0 | 0 | 0 |
| transport:markdown_escape | 92 | 0 | 92 | 0 | 0 | 0 |
| transport:trailing_period | 122 | 0 | 122 | 0 | 0 | 0 |
| transport:unicode_look_alikes | 117 | 0 | 117 | 0 | 0 | 0 |
