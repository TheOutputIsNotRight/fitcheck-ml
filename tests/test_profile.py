from fitcheck import profile as p


def test_cv_education_takes_highest():
    assert p.cv_education("B.S. in Biology, then a Master of Science (M.S.) in Statistics") == 4
    assert p.cv_education("High school diploma") == 1
    assert p.cv_education("No degree listed") == 0


def test_job_education_takes_minimum():
    assert p.job_education("Bachelor's degree required; Master's preferred") == 3


def test_cv_experience_from_date_ranges():
    cv = "Accountant, 08/2014-05/2015 ... Clerk, Jan 2010 to Dec 2012 ... Analyst 2016 - Current. Certified 2018"
    assert p.cv_experience_years(cv) == 8  # 2010 -> 2018 (latest year in the CV)


def test_cv_experience_fallback_phrase():
    assert p.cv_experience_years("Over 5 years of professional experience in sales") == 5


def test_job_experience_minimum():
    assert p.job_experience_years("3+ years of experience with Python; 5 years experience preferred") == 3


def test_seniority_rules():
    assert p.seniority_from_title("Software Engineering Intern") == 0
    assert p.seniority_from_title("Sr. Data Engineer") == 3
    assert p.seniority_from_title("Data Engineer") is None
    assert p.job_seniority("Data Engineer", "", "Entry level") == 1
    assert p.seniority_from_years(4) == 2


def test_ms_office_is_not_a_masters_degree():
    assert p.cv_education("Proficient in MS Office, MS Excel and BS reporting tools") == 0
    assert p.cv_education("MS in Computer Science, BS in Math") == 4
    assert p.cv_education("B.A. in Economics") == 3


def test_unknown_job_seniority_is_mid_not_intern():
    assert p.job_seniority("Data Engineer", "Great team, apply now") == 2
    assert p.seniority_from_years(0) == 1
