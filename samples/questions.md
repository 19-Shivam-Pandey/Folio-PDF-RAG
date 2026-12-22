# Sample questions

The three two-page Larkspur Works staff policies are original fictional documents made for this exercise. Load all three from the home page, then try these in order.

| Question | Expected evidence |
|---|---|
| What is the hotel reimbursement limit? | USD 180 a night including taxes, travel.pdf p. 2 |
| What is the hotel reimbursement limit and when must I submit travel expense claims? | The hotel limit above plus 14 calendar days after returning from the trip, expenses.pdf p. 1 |
| When are travel expense claims due? | 14 calendar days after returning, expenses.pdf p. 1 |
| What is the standard laptop loan period? | 21 days, equipment.pdf p. 1 |
| Where should I return my laptop and charger? | Service desk on level three, equipment.pdf p. 2 |
| What is the hotel cancellation fee? | No answer. Cancellations are mentioned but no fee is specified. |
| What is the dental allowance? | No answer. There is no dental policy. |

Delete travel.pdf and repeat the first two questions. The first should have no sources. The second should mark part 1 unknown and cite only the expense policy. Equipment and expense questions should still work. Upload a blank PDF to check that an error leaves the other documents accessible.

## Longer policies and paraphrases

The two original fictional policies [fieldwork.pdf](fieldwork.pdf) and [archives.pdf](archives.pdf) each have two long pages. Use Upload PDF for these files. The sample shortcut loads the three short policies.

| Question | Expected evidence |
|---|---|
| How much can I spend per night on accommodation? | USD 180 including taxes, travel p. 2 |
| What is the maximum nightly hotel allowance? | USD 180 including taxes, travel p. 2 |
| How long can I borrow a laptop? | 21 days, equipment p. 1 |
| How soon after my trip do I have to file for reimbursement? | 14 calendar days, expenses p. 1 |
| What is the field permit fee and what is the archive scanning charge? | USD 65 per visitor, fieldwork p. 1 and USD 8 per volume, archives p. 2 |
| What is the archive scanning discount? | Unknown. A charge does not establish a discount. |

The full [evaluation labels](../evaluation/labels.json) include page numbers, evidence sentences and expected facts.

## Scope and cache checks

1. Ask "Search only travel.pdf, pages 2-4. What is the hotel reimbursement limit?" Expect USD 180 from page 2.
2. Repeat that question in the same chat and check the cached indicator. Set the end page to 1 in the UI and ask the question without the inline directive. Expect no answer.
3. Clear filters. Ask "What is the hotel limit and when must I submit travel expense claims?" Expect both named policies. Delete travel.pdf and repeat. Only the deadline should remain.
4. For a document with separately labeled lists, compare "List the functional requirements" and "List the non-functional requirements". Check each bullet against its own heading.

## Automatic extraction check

Use fictional material. Save "The shipping limit is USD 72." as a UTF-8 TXT file and make a legible PNG of the same sentence. Upload each separately. Ask "What is the shipping limit?" and check the page 1 citation. Only the image should display the OCR label. Clear the first upload before testing the second. Delete the last relevant document and repeat to check that no stale citation remains. Ambiguous OCR can be inspected in the source preview.

## Conversation memory check

Save these fictional lines as `Activities.txt` and upload the file.

```text
Cycling is physical exercise. The benefits of cycling include improved endurance.
The risks of cycling include fatigue. Swimming is water exercise.
```

1. Ask "What is cycling?" and select **New chat**.
2. Ask "What are its benefits?" Expect improved endurance with the source on page 1.
3. Ask "And the risks?" Expect fatigue. Reload and click the citation.
4. Ask "What was my last question?" Expect "And the risks?".
5. Open **Recent chats** and select the first chat. After **Clear memory**, ask "What are its risks?" Expect a clarification. The file remains available.
