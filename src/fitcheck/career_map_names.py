"""Human-chosen names for the GMM career families (D8: named AFTER looking).

The GMM numbers its families 0..K-1. Each name below was chosen by reading
reports/career_map_families.txt: the family's most typical occupations, the
official O*NET families they come from, and the ratings it is highest on.
The numbering is reproducible because the model uses a fixed random seed;
if the data or settings change, re-read the summary and rename.
"""

FAMILY_NAMES: dict[int, str] = {
    0: "Production & Machine Operation",       # machine setters/operators; high on Operation and Control
    1: "Engineering & Architecture",           # civil/aerospace/chemical engineers, architects
    2: "Teaching & Training",                  # school teachers, tutors; high on Instructing
    3: "Legal & Administrative Records",       # law clerks, paralegals, title examiners
    4: "Customer-Facing Service",              # cashiers, attendants, housekeeping
    5: "Transportation & Aviation",            # pilots, air traffic controllers, rail
    6: "Life Sciences & Research",             # biologists, geneticists, epidemiologists
    7: "Sales & Client Acquisition",           # sales reps, insurance and real-estate agents
    8: "Installation & Repair",                # equipment installers and repairers
    9: "Food Science & Preparation",           # cooks, food scientists, butchers
    10: "Energy & Technical Operations",       # nuclear/chemical technicians, plant managers
    11: "Therapy & Counseling",                # therapists, counselors, social workers
    12: "Humanities & Cultural Studies",       # historians, curators, language professors
    13: "Management & Operations Leadership",  # chief executives, operations managers
    14: "Medicine & Clinical Practice",        # physicians, nurse practitioners, PAs
    15: "Construction Trades",                 # iron workers, roofers, glaziers
    16: "Software, IT & Cybersecurity",        # software developers, network architects, pen testers
    17: "Arts, Design & Media",                # art directors, graphic designers, editors
    18: "Clinical Lab & Diagnostics",          # lab technologists, sonographers
    19: "Quantitative Analysis & Finance",     # economists, actuaries, quants, BI analysts
    20: "Public Safety & Security",            # police, correctional officers, dispatchers
}
