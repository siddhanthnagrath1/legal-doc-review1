"""
Synthetic legal contracts used as task fixtures.
All contracts are fictional and created solely for agent evaluation.
"""
from typing import Any, Dict

# ---------------------------------------------------------------------------
# TASK 1 (EASY): Simple Service Agreement — identify parties & contract type
# ---------------------------------------------------------------------------

CONTRACT_EASY = """
SERVICE AGREEMENT

This Service Agreement ("Agreement") is entered into as of January 15, 2024
("Effective Date") by and between:

Acme Software Solutions Inc., a Delaware corporation with its principal place
of business at 123 Tech Park Drive, Wilmington, DE 19801 ("Service Provider"),

and

GlobalRetail Corp., a New York corporation with its principal place of
business at 456 Commerce Avenue, New York, NY 10001 ("Client").

1. SERVICES
Service Provider agrees to provide software development and maintenance
services as described in Exhibit A attached hereto ("Services").

2. TERM
This Agreement shall commence on the Effective Date and continue for a period
of twelve (12) months, unless earlier terminated pursuant to Section 7.
The Agreement may be renewed by mutual written consent for successive one-year
terms.

3. COMPENSATION
Client shall pay Service Provider a monthly retainer of USD 15,000, due within
30 days of invoice. Late payments shall accrue interest at 1.5% per month.

4. INTELLECTUAL PROPERTY
All work product created by Service Provider under this Agreement shall be
considered work-for-hire and shall be the exclusive property of Client upon
full payment of all fees.

5. CONFIDENTIALITY
Each party agrees to maintain the confidentiality of the other party's
proprietary information and trade secrets for a period of three (3) years
following termination of this Agreement.

6. LIMITATION OF LIABILITY
In no event shall either party be liable for indirect, incidental, or
consequential damages. Service Provider's total liability shall not exceed
the fees paid in the three (3) months preceding the claim.

7. TERMINATION
Either party may terminate this Agreement upon 30 days' written notice.
Client may terminate immediately for material breach by Service Provider.

8. GOVERNING LAW
This Agreement shall be governed by the laws of the State of Delaware.

IN WITNESS WHEREOF, the parties have executed this Agreement as of the date
first written above.

ACME SOFTWARE SOLUTIONS INC.         GLOBALRETAIL CORP.
By: ___________________________      By: ___________________________
Name: Sarah Chen                     Name: Marcus Webb
Title: Chief Executive Officer       Title: VP of Technology
Date: January 15, 2024               Date: January 15, 2024
"""

GROUND_TRUTH_EASY: Dict[str, Any] = {
    "contract_type": "service_agreement",
    "parties": [
        {"name": "Acme Software Solutions Inc.", "role": "Service Provider"},
        {"name": "GlobalRetail Corp.", "role": "Client"},
    ],
    "key_dates": [
        {"label": "effective_date", "date_str": "January 15, 2024"},
        {"label": "term_length", "date_str": "12 months"},
    ],
    "contract_type_aliases": [
        "service agreement", "services agreement", "service contract",
        "software services agreement", "professional services agreement"
    ],
}

# ---------------------------------------------------------------------------
# TASK 2 (MEDIUM): Employment Agreement — extract obligations + flag risks
# ---------------------------------------------------------------------------

CONTRACT_MEDIUM = """
EMPLOYMENT AGREEMENT

This Employment Agreement ("Agreement") is made effective as of March 1, 2024,
between NovaTech Dynamics Ltd., a California corporation ("Company"), and
Dr. Priya Ramaswamy ("Employee").

1. POSITION AND DUTIES
Employee is hired as Chief Data Scientist. Employee shall devote her full
business time and best efforts to the Company. Employee shall report directly
to the Chief Technology Officer.

2. COMPENSATION
a) Base Salary: USD 280,000 per annum, paid bi-weekly.
b) Annual Bonus: Target of 25% of base salary, subject to performance
   metrics determined solely at Company's discretion.
c) Equity: 0.5% of Company equity, vesting over 4 years with a 1-year cliff.

3. BENEFITS
Employee shall be entitled to standard health, dental, and vision insurance,
20 days PTO per year, and participation in the Company 401(k) plan.

4. INTELLECTUAL PROPERTY ASSIGNMENT
Employee hereby irrevocably assigns to Company all right, title, and interest
in any and all inventions, discoveries, developments, improvements, or works of
authorship ("Inventions") that Employee conceives, creates, or develops during
employment, INCLUDING inventions made during Employee's personal time if they
relate in any way to Company's current or anticipated business activities.

5. NON-COMPETE
For a period of TWO (2) YEARS following termination of employment, Employee
shall not, directly or indirectly, engage in, own, manage, operate, or be
employed by any business that competes with Company within the United States.

6. NON-SOLICITATION
For TWO (2) YEARS following termination, Employee shall not solicit any
Company employee, contractor, or client.

7. AT-WILL EMPLOYMENT
Employment is at-will. Company may terminate Employee at any time, with or
without cause, with or without notice.

8. ARBITRATION
All disputes arising from this Agreement or Employee's employment shall be
resolved through binding arbitration under AAA Commercial Rules. Employee
WAIVES THE RIGHT TO A JURY TRIAL AND CLASS ACTION PARTICIPATION.

9. SEVERANCE
If terminated without cause after 12 months of service, Employee shall
receive 3 months' base salary as severance.

10. GOVERNING LAW
This Agreement shall be governed by California law.

NOVATECH DYNAMICS LTD.               DR. PRIYA RAMASWAMY
By: ___________________________      ___________________________
Name: Jonathan Hartley               Signature
Title: CEO
Date: February 28, 2024              Date: February 28, 2024
"""

GROUND_TRUTH_MEDIUM: Dict[str, Any] = {
    "contract_type": "employment_agreement",
    "parties": [
        {"name": "NovaTech Dynamics Ltd.", "role": "Company/Employer"},
        {"name": "Dr. Priya Ramaswamy", "role": "Employee"},
    ],
    "key_dates": [
        {"label": "effective_date", "date_str": "March 1, 2024"},
        {"label": "non_compete_period", "date_str": "2 years"},
        {"label": "equity_vesting", "date_str": "4 years"},
    ],
    "obligations": [
        {"party": "Employee", "obligation": "Devote full business time to Company"},
        {"party": "Employee", "obligation": "Assign all inventions to Company"},
        {"party": "Employee", "obligation": "Non-compete for 2 years post-termination"},
        {"party": "Employee", "obligation": "Non-solicitation for 2 years post-termination"},
        {"party": "Company", "obligation": "Pay base salary of USD 280,000 per annum"},
        {"party": "Company", "obligation": "Provide health, dental, vision insurance and 401k"},
        {"party": "Company", "obligation": "Pay 3 months severance if terminated without cause after 12 months"},
    ],
    "risk_clauses": [
        {
            "title": "Overbroad IP Assignment",
            "severity": "high",
            "reason": "Section 4 assigns inventions made on personal time, which may be unenforceable in California (Labor Code §2870)"
        },
        {
            "title": "2-Year Non-Compete",
            "severity": "high",
            "reason": "Non-competes are generally void and unenforceable in California under Business & Professions Code §16600"
        },
        {
            "title": "Mandatory Arbitration + Jury Waiver",
            "severity": "medium",
            "reason": "Waiver of jury trial and class action may be subject to unconscionability challenge"
        },
        {
            "title": "At-Will with No Notice",
            "severity": "medium",
            "reason": "Company can terminate with no notice; combined with bonus discretion, creates high employee risk"
        },
    ],
    "missing_clauses": [
        "Change of control / acquisition protections",
        "Expense reimbursement policy",
        "Relocation assistance",
    ],
}

# ---------------------------------------------------------------------------
# TASK 3 (HARD): M&A Asset Purchase Agreement — full analysis
# ---------------------------------------------------------------------------

CONTRACT_HARD = """
ASSET PURCHASE AGREEMENT

This Asset Purchase Agreement ("Agreement") is entered into as of June 30, 2024
("Signing Date") by and among:

ACQUIRER: Meridian Holdings Group LLC, a Delaware limited liability company
("Buyer"), and

TARGET: Cascade Analytics Inc., a Washington corporation ("Seller"), and

GUARANTOR: Robert A. Fishburn, an individual ("Principal Shareholder"), solely
with respect to Sections 8 and 11 herein.

RECITALS
Seller owns and operates a data analytics platform business (the "Business").
Buyer desires to purchase substantially all of the assets of the Business, and
Seller desires to sell such assets, on the terms and conditions set forth herein.

1. PURCHASED ASSETS
Buyer agrees to purchase all right, title, and interest in:
(a) All software code, algorithms, and data models;
(b) Customer contracts and relationships (Schedule 1.1(b));
(c) The domain name cascadeanalytics.io and associated IP;
(d) Tangible assets listed in Schedule 1.1(d);
(e) Goodwill of the Business.

2. EXCLUDED ASSETS
The following are NOT included in the sale:
(a) Cash and cash equivalents held as of Closing;
(b) Seller's corporate records and tax filings;
(c) The "Cascade" trademark (subject to 18-month license in Section 5.3).

3. ASSUMED LIABILITIES
Buyer shall assume only those liabilities expressly listed in Schedule 3.1.
All other liabilities remain with Seller.

4. PURCHASE PRICE AND PAYMENT
4.1 Base Purchase Price: USD 47,500,000 ("Base Price").
4.2 Earnout: Up to USD 12,500,000 in additional consideration based on
    Business revenue performance in the 24 months following Closing:
    — Tier 1: USD 5,000,000 if annual revenue ≥ USD 18,000,000 in Year 1
    — Tier 2: USD 7,500,000 if annual revenue ≥ USD 22,000,000 in Year 2
4.3 Escrow: USD 4,750,000 (10% of Base Price) held in escrow for 18 months
    as security for indemnification claims.
4.4 Working Capital Adjustment: Purchase price shall be adjusted dollar-for-dollar
    based on deviation from target working capital of USD 2,100,000 at Closing.

5. REPRESENTATIONS AND WARRANTIES
5.1 Seller represents that:
(a) It has good and marketable title to all Purchased Assets, free of liens;
(b) No litigation is pending or threatened against the Business;
(c) Customer contracts listed in Schedule 1.1(b) are valid and in full force;
(d) Financial statements for FY2022 and FY2023 fairly present the financial
    condition of the Business (GAAP compliant);
(e) No material adverse change has occurred since December 31, 2023.

5.2 Buyer represents that it has the authority and financing to consummate
the transactions contemplated herein.

6. COVENANTS
6.1 Pre-Closing Covenants (Seller):
(a) Operate Business in ordinary course;
(b) Not enter contracts exceeding USD 50,000 without Buyer consent;
(c) Provide reasonable access for due diligence.

6.2 Post-Closing Covenants:
(a) Seller and Principal Shareholder shall not compete with the Business
    for FIVE (5) YEARS in North America;
(b) Seller shall not solicit Business customers or employees for THREE (3) YEARS;
(c) Buyer shall offer employment to key employees listed in Schedule 6.2(c).

7. CONDITIONS TO CLOSING
7.1 Mutual conditions: No governmental order prohibiting the transaction.
7.2 Buyer's conditions: (a) Representations true at Closing; (b) No Material
    Adverse Effect; (c) HSR Act waiting period expired or terminated;
    (d) Key employee retention agreements executed.
7.3 Seller's conditions: (a) Buyer representations true; (b) Purchase price
    delivered.

8. INDEMNIFICATION
8.1 Seller and Principal Shareholder (jointly and severally) shall indemnify
    Buyer for losses arising from: (a) breach of representations/warranties;
    (b) excluded liabilities; (c) pre-closing taxes.
8.2 Survival: General representations survive 18 months; fraud and IP
    representations survive 5 years; tax representations survive the
    applicable statute of limitations.
8.3 Cap: Seller's indemnification liability shall not exceed USD 9,500,000
    (20% of Base Price), except for fraud (uncapped).
8.4 Basket: No indemnification claims until losses exceed USD 237,500
    (0.5% of Base Price) in aggregate ("Deductible").

9. CLOSING
Closing shall occur on the later of: (i) the 5th business day after all
conditions satisfied, or (ii) August 15, 2024 ("Target Closing Date").

10. TERMINATION
Either party may terminate if Closing has not occurred by October 31, 2024
("Outside Date"). Buyer may terminate if Material Adverse Effect occurs.
Seller may terminate if Buyer fails to deliver purchase price at Closing,
triggering a reverse termination fee of USD 2,375,000 (5% of Base Price).

11. PERSONAL GUARANTEE
Principal Shareholder personally guarantees Seller's obligations under
Section 8 (indemnification) up to USD 4,750,000.

12. MISCELLANEOUS
12.1 Governing Law: Delaware.
12.2 Dispute Resolution: Exclusive jurisdiction in Delaware Court of Chancery.
12.3 Entire Agreement: Supersedes all prior agreements.
12.4 Amendment: Only by written instrument signed by all parties.

MERIDIAN HOLDINGS GROUP LLC        CASCADE ANALYTICS INC.
By: ___________________________    By: ___________________________
Name: Diana Kowalski               Name: Robert A. Fishburn
Title: Managing Member             Title: CEO & Principal Shareholder
Date: June 30, 2024                Date: June 30, 2024
"""

GROUND_TRUTH_HARD: Dict[str, Any] = {
    "contract_type": "asset_purchase_agreement",
    "parties": [
        {"name": "Meridian Holdings Group LLC", "role": "Buyer/Acquirer"},
        {"name": "Cascade Analytics Inc.", "role": "Seller/Target"},
        {"name": "Robert A. Fishburn", "role": "Principal Shareholder/Guarantor"},
    ],
    "key_dates": [
        {"label": "signing_date", "date_str": "June 30, 2024"},
        {"label": "target_closing_date", "date_str": "August 15, 2024"},
        {"label": "outside_date", "date_str": "October 31, 2024"},
        {"label": "escrow_period", "date_str": "18 months"},
        {"label": "non_compete_period", "date_str": "5 years"},
    ],
    "obligations": [
        {"party": "Seller", "obligation": "Transfer all Purchased Assets at Closing"},
        {"party": "Seller", "obligation": "Operate Business in ordinary course pre-closing"},
        {"party": "Seller", "obligation": "Non-compete for 5 years in North America"},
        {"party": "Seller", "obligation": "Non-solicitation of customers/employees for 3 years"},
        {"party": "Seller", "obligation": "Indemnify Buyer for breach of representations"},
        {"party": "Buyer", "obligation": "Pay Base Purchase Price of USD 47,500,000 at Closing"},
        {"party": "Buyer", "obligation": "Pay Earnout up to USD 12,500,000 based on revenue milestones"},
        {"party": "Buyer", "obligation": "Offer employment to key employees per Schedule 6.2(c)"},
        {"party": "Principal Shareholder", "obligation": "Personal guarantee of indemnification up to USD 4,750,000"},
    ],
    "risk_clauses": [
        {
            "title": "Earnout Measurement Risk",
            "severity": "high",
            "reason": "Buyer controls the Business post-closing and can influence revenue figures that determine earnout payments"
        },
        {
            "title": "Indemnification Cap Below Escrow Ceiling",
            "severity": "medium",
            "reason": "Cap of 20% ($9.5M) may be insufficient for material IP or tax breaches; fraud carve-out is uncapped"
        },
        {
            "title": "Joint and Several Liability on Principal Shareholder",
            "severity": "high",
            "reason": "Individual is personally liable for corporate indemnification — highly unusual and risky for Seller side"
        },
        {
            "title": "HSR Condition Without Termination Fee Symmetry",
            "severity": "medium",
            "reason": "Regulatory failure terminates deal without fee to Seller, while Buyer failure triggers $2.375M reverse termination fee"
        },
        {
            "title": "Trademark Excluded but Licensed",
            "severity": "low",
            "reason": "18-month license for 'Cascade' trademark creates transition dependency; unclear what happens at license expiry"
        },
    ],
    "missing_clauses": [
        "Material Adverse Effect (MAE) definition",
        "Employee benefit continuation obligations",
        "Data privacy / GDPR compliance representations",
        "Cybersecurity incident representations",
        "Environmental liability representations",
    ],
    "financial_summary": {
        "base_price_usd": 47500000,
        "max_earnout_usd": 12500000,
        "escrow_usd": 4750000,
        "indemnification_cap_usd": 9500000,
        "reverse_termination_fee_usd": 2375000,
        "total_max_consideration_usd": 60000000,
    },
}

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

TASK_REGISTRY: Dict[str, Dict] = {
    "task_easy": {
        "id": "task_easy",
        "difficulty": "easy",
        "description": (
            "Review the provided Service Agreement. Your objectives:\n"
            "1. Classify the contract type.\n"
            "2. Identify all contracting parties and their roles.\n"
            "3. Extract key dates (effective date, term).\n"
            "Signal completion with the 'finish' action."
        ),
        "contract": CONTRACT_EASY,
        "ground_truth": GROUND_TRUTH_EASY,
        "required_actions": ["classify_contract", "extract_parties", "extract_dates"],
        "max_steps": 6,
        "target_score": 0.8,
    },
    "task_medium": {
        "id": "task_medium",
        "difficulty": "medium",
        "description": (
            "Review the provided Employment Agreement. Your objectives:\n"
            "1. Classify the contract type.\n"
            "2. Identify all parties and their roles.\n"
            "3. Extract all material obligations per party.\n"
            "4. Flag any unusual or legally risky clauses with severity and reasoning.\n"
            "5. Identify any standard clauses that are missing.\n"
            "Signal completion with the 'finish' action."
        ),
        "contract": CONTRACT_MEDIUM,
        "ground_truth": GROUND_TRUTH_MEDIUM,
        "required_actions": ["classify_contract", "extract_parties", "extract_obligations",
                             "flag_risk_clauses", "identify_missing"],
        "max_steps": 10,
        "target_score": 0.7,
    },
    "task_hard": {
        "id": "task_hard",
        "difficulty": "hard",
        "description": (
            "Review the provided Asset Purchase Agreement (M&A transaction). Your objectives:\n"
            "1. Classify the contract type.\n"
            "2. Identify all parties (including guarantors) and roles.\n"
            "3. Extract all material obligations per party.\n"
            "4. Extract all key dates and deadlines.\n"
            "5. Flag risky or unusual clauses with severity and legal reasoning.\n"
            "6. Identify missing standard M&A clauses.\n"
            "7. Produce a concise executive summary including deal economics.\n"
            "Signal completion with the 'finish' action."
        ),
        "contract": CONTRACT_HARD,
        "ground_truth": GROUND_TRUTH_HARD,
        "required_actions": ["classify_contract", "extract_parties", "extract_obligations",
                             "extract_dates", "flag_risk_clauses", "identify_missing", "summarize"],
        "max_steps": 15,
        "target_score": 0.6,
    },
}
