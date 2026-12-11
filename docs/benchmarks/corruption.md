# Corruption test

Every known model mistake applied to every reference call of the benchmark, through the same pipeline a model's call takes. Each corrupted call must give the clean call's result or fail with a typed reason; anything else is a defect.

1185 corrupted calls over 202 reference calls (48 tools), mode `pr`: **0 different verified results**, 0 untyped failures; 1171 recovered without a model call (98.8%), 14 diagnosed.

| Operator | Applied | Same | Same after cleaning | Diagnosed | Untyped | Different |
| --- | --- | --- | --- | --- | --- | --- |
| derivative:joined | 3 | 3 | 0 | 0 | 0 | 0 |
| derivative:latex_letter_run | 6 | 0 | 0 | 6 | 0 | 0 |
| derivative:leibniz | 3 | 0 | 0 | 3 | 0 | 0 |
| derivative:spaced | 3 | 3 | 0 | 0 | 0 | 0 |
| derivative:upper | 3 | 3 | 0 | 0 | 0 | 0 |
| names:control_escape | 10 | 0 | 10 | 0 | 0 | 0 |
| names:latex_greek | 10 | 0 | 10 | 0 | 0 | 0 |
| shape:assignment_prefix | 23 | 0 | 23 | 0 | 0 | 0 |
| shape:flat_entries | 1 | 0 | 1 | 0 | 0 | 0 |
| shape:formula_alias | 118 | 0 | 118 | 0 | 0 | 0 |
| shape:json_as_string | 118 | 0 | 116 | 2 | 0 | 0 |
| shape:kind_wrapped | 10 | 0 | 10 | 0 | 0 | 0 |
| shape:list_as_string | 46 | 0 | 43 | 3 | 0 | 0 |
| shape:number_as_string | 5 | 5 | 0 | 0 | 0 | 0 |
| shape:redundant_size | 1 | 0 | 1 | 0 | 0 | 0 |
| syntax:braced_exponent | 3 | 3 | 0 | 0 | 0 | 0 |
| transport:code_fence | 156 | 0 | 156 | 0 | 0 | 0 |
| transport:control_escape | 60 | 0 | 60 | 0 | 0 | 0 |
| transport:dollar_wrapper | 156 | 0 | 156 | 0 | 0 | 0 |
| transport:doubled_backslash | 114 | 0 | 114 | 0 | 0 | 0 |
| transport:markdown_escape | 93 | 0 | 93 | 0 | 0 | 0 |
| transport:trailing_period | 125 | 0 | 125 | 0 | 0 | 0 |
| transport:unicode_look_alikes | 118 | 0 | 118 | 0 | 0 | 0 |
