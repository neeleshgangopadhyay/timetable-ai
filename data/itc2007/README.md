# ITC-2007 Track 3 instances (Curriculum-Based Course Timetabling)

The 21 `comp01.ctt` … `comp21.ctt` benchmark instances are **not committed** to this
repository. They are research data published by the University of Udine for the Second
International Timetabling Competition, and are redistributed here by reference rather
than by copy.

To fetch them:

    git clone https://git.code.sf.net/p/cpsolver/itc2007 cpsolver-itc2007
    cp cpsolver-itc2007/data/ctt/*.ctt data/itc2007/

The test suite and CI do not depend on these files — `bench/generate.py` produces a
synthetic scaling suite for that. The real instances are used for the benchmark table
in the project README.

## Note on instance names

Each file carries the original anonymised Udine instance name in its `Name:` header,
not the competition number: `comp01.ctt` reads `Fis0506-1`. Published result tables
index by competition number, so benchmark output keys on the filename.