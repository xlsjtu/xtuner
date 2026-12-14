"""V4 record rendering with the model-owned tokenizer.

The v4_semantics package dispatches v1 or native JSON v2 rendering by record. ModelTokenizer.encode_messages emits
UNSHIFTED labels. The messages adapter's convert method shifts once; v4_windowing.windows only slices SHIFTED labels.
No data-side tokenizer override or implicit native wrapper import occurs here.
"""
