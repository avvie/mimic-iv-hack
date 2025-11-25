CREATE TABLE PreliminaryDataTransform AS
SELECT
    i.subject_id,
	i.stay_id,
	p.gender,
	p.anchor_age,
	p.dod,
	a.race,
	a.marital_status,
	i.los
FROM
	icustays AS i 
INNER JOIN
    admissions AS a ON i.subject_id = a.subject_id -- The join condition between 
INNER JOIN 
	    patients AS p ON i.subject_id = p.subject_id