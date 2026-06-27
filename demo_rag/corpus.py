"""HR-policy corpus for the demo RAG service.

12 short, single-fact documents. The corpus COVERS common HR questions but
DELIBERATELY OMITS several topics, so questions about those topics retrieve only
irrelevant chunks and the answer can't be grounded — which ragdx diagnoses as
`retrieval_miss`.

  COVERED      : vacation, sick leave, parental leave, remote work, probation,
                 resignation notice, 401(k) match, travel-expense reimbursement,
                 working hours, health-insurance enrollment, performance reviews,
                 code of conduct.

  NOT COVERED  : executive/CEO compensation, equity / stock options, severance &
                 layoff terms, sabbaticals, tuition reimbursement, relocation
                 packages, gym / wellness stipend, pet policy.
                 -> ask about any of these to see a retrieval miss.
"""

DOCS = [
    "Full-time employees accrue 20 paid vacation days per year, rising to 25 days after five years of service.",
    "Employees receive 10 paid sick days per year. A doctor's note is required for absences longer than three consecutive days.",
    "Employees who have completed 12 months of continuous service are eligible for up to 12 weeks of paid parental leave.",
    "Under the hybrid work policy, employees may work remotely up to 3 days per week with manager approval.",
    "New full-time hires serve a 90-day probationary period before becoming eligible for benefits.",
    "Employees resigning from a permanent role must provide 30 days of written notice.",
    "The company matches 401(k) contributions up to 4% of an employee's salary.",
    "Business travel expenses are reimbursed with itemized receipts for any expense over $25, submitted within 30 days.",
    "Standard working hours are Monday to Friday, 9:00am to 5:30pm, with a one-hour unpaid lunch break.",
    "Health insurance enrollment occurs during the first 30 days of employment or the annual open-enrollment window in November.",
    "Performance reviews are conducted twice a year, in June and December.",
    "The code of conduct prohibits harassment and requires employees to report conflicts of interest to HR.",
]
