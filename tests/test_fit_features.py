from fitcheck.fit_features import missing_skills, skill_coverage


def test_coverage_ignores_soft_skills_when_hard_ones_exist():
    job = {"Python", "SQL", "Communication"}
    assert skill_coverage({"Python"}, job) == 0.5
    assert missing_skills({"Python"}, job) == ["SQL"]


def test_coverage_uses_soft_skills_when_job_lists_only_those():
    assert skill_coverage({"Communication"}, {"Communication"}) == 1.0


def test_coverage_of_empty_job_is_zero():
    assert skill_coverage({"Python"}, set()) == 0.0
