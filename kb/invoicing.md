# Invoicing guide (sample knowledge base)
## Creating and sending
Creating an invoice only produces a draft. The customer can pay it after the invoice is sent, so "send an invoice" is two API calls: create, then send.
## Reminders and cancellation
Unpaid sent invoices can be reminded. A sent invoice is cancelled; only drafts and cancelled or scheduled invoices should be deleted.
