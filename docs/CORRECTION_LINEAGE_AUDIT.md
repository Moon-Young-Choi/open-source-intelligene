# OpenDART correction-lineage audit

**Reviewed:** 2026-07-19 KST<br>
**Scope:** official OpenDART disclosure index and original-document APIs

## Result

The official disclosure-index response is sufficient to retain correction
versions as independent receipts, but it is not sufficient to construct exact
original/correction families. However, the official DART filing-detail viewer
does expose an explicit family selector that enumerates related receipt numbers.

- The [disclosure search API guide](https://opendart.fss.or.kr/guide/detail.do?apiGrpCd=DS001&apiId=2019001)
  documents `last_reprt_at=N`, which includes correction reports, and exposes
  `rcept_no`, `report_nm`, and correction-related `rm` markers.
- That response contract does not expose an original receipt number, a replaced
  receipt number, or another exact family-link field.
- The [original document API guide](https://opendart.fss.or.kr/guide/detail.do?apiGrpCd=DS001&apiId=2019003)
  retrieves a ZIP by one supplied `rcept_no`; it does not document a response
  field linking that receipt to every prior or corrected receipt.
- The official [DART filing detail viewer](https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20240102800001)
  contains `select#family`; its `option` values are explicit
  `rcpNo=<14 digits>` links for the original and corrected filing versions in
  that body family. The reviewed correction-marked pilot receipt was present in
  that list with its original and other correction receipts.

Report-name prefixes and `rm=정` remain markers, not lineage. The family selector
is the source-derived linkage. Its HTML must be retained exactly and parsed by
element ID/value contract; receipt grouping must not depend on its visible
report-name/date text.

## Enforced policy

1. Collect and source-lock every returned receipt independently with
   `last_reprt_at=N`.
2. Snapshot the official detail page for every correction-marked corpus receipt,
   retain the exact raw hash, and parse only `select#family` receipt values.
3. Require overlapping snapshots to return the same complete family. Assign
   corpus receipts not linked by any correction snapshot as source-anchored
   singletons, then hash every family and the complete registry.
4. Reject any evaluation receipt missing from that registry.
5. Do not group by issuer, visible report name, date proximity, or `rm` text.

The viewer is an official but undocumented HTML contract, so any missing
selector, requested receipt, invalid value, conflicting overlap, or page-shape
change fails closed. G9 fold creation cannot proceed until all marked corpus
receipts have exact viewer snapshots and every corpus receipt is present in the
resulting registry.
