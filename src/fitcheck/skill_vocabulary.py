"""Curated skill vocabulary: canonical skill names and the aliases people write.

Format: one line per skill, ``Canonical name | alias | alias ...``, grouped by
``[Category]`` headers. Matching is case-insensitive on whole tokens, so
"Node.js" in a CV matches the alias "node.js". The canonical name is always
an alias too.

Names that are ordinary words, letters or first names (R, C, Go, Excel,
Spring, Ruby, "rest"...) are NOT plain aliases, because they would match
normal sentences ("excel in", "Spring 2020", "the rest of"). They are handled
by ``CASE_SENSITIVE_SKILLS`` instead.

O*NET's "hot" and "in-demand" technologies are added on top of this list
automatically (see ``skills.build_vocabulary``).
"""

VOCABULARY = """
[Programming languages]
Python | python3
Java | core java | java se | java ee | j2ee
JavaScript | js | javascript es6 | es6 | ecmascript
TypeScript
C++ | cpp | c plus plus
C# | c sharp | csharp
PHP
Kotlin
Scala
Perl
MATLAB
SAS | sas programming | sas base
Visual Basic | vba | vb.net | visual basic for applications
Shell scripting | bash | shell script | shell scripts | powershell | zsh
SQL | structured query language | t-sql | tsql | pl/sql | plsql | sql queries
Haskell
Assembly language
COBOL
Fortran
Lua
Objective-C | objective c
Solidity

[Web development]
HTML | html5 | hypertext markup language
CSS | css3 | cascading style sheets
React.js | react.js | reactjs | react js
Angular | angularjs | angular.js
Vue.js | vue | vuejs
Next.js | nextjs
Node.js | nodejs | node js
Express.js | expressjs
jQuery
Bootstrap
Tailwind CSS | tailwind
Sass | scss
Redux
GraphQL
REST APIs | restful | rest api | rest apis | restful apis | restful services | web services
AJAX
WordPress
Webpack
Django
Flask
FastAPI
Spring Framework | spring boot | springboot | spring mvc
ASP.NET | asp.net mvc | asp.net core
.NET | dotnet | .net framework | .net core
Ruby on Rails | rails
Laravel
XML | extensible markup language
JSON

[Mobile development]
Android | android development | android sdk
iOS | ios development
React Native
Flutter
Xamarin

[Data science and machine learning]
Machine learning | machine-learning
Deep learning
Natural language processing | nlp
Computer vision
Statistics | statistical analysis | statistical modeling | statistical modelling
Data analysis | data analytics | analyzing data | analyze data
Data visualization | data visualisation | dashboards | dashboarding
pandas
NumPy
scikit-learn | sklearn | scikit learn
TensorFlow
PyTorch
Keras
Apache Spark | pyspark | spark sql
Apache Hadoop | hadoop | hdfs | mapreduce
Apache Kafka | kafka
Apache Airflow | airflow
dbt
ETL | etl pipelines | extract transform load
Data engineering | data pipelines | data pipeline
Data modeling | data modelling
Data warehousing | data warehouse
Big data
A/B testing | ab testing | experimentation
Predictive modeling | predictive modelling | predictive analytics
Jupyter | jupyter notebook | jupyter notebooks
SPSS | ibm spss
Stata
Minitab
Generative AI | genai | large language models | llm | llms

[Business intelligence and analytics tools]
Tableau
Power BI | powerbi | microsoft power bi
Looker
Qlik | qlikview | qlik sense
Google Analytics
Alteryx
Microsoft Excel | ms excel | advanced excel | pivot tables | pivot table | vlookup | spreadsheets
Google Sheets

[Databases]
MySQL
PostgreSQL | postgres
Microsoft SQL Server | sql server | mssql | ms sql
Oracle Database | oracle db
MongoDB | mongo
Redis
Cassandra | apache cassandra
Elasticsearch | elastic search | elk
DynamoDB
SQLite
NoSQL
Snowflake
Google BigQuery | bigquery
Amazon Redshift | redshift
Databricks
Microsoft Access | ms access

[Cloud and DevOps]
Amazon Web Services | aws | amazon aws
Microsoft Azure | azure
Google Cloud Platform | gcp | google cloud
Docker | containers | containerization
Kubernetes | k8s
Terraform
Ansible
Chef (configuration management) | chef infra | opscode chef
Puppet (configuration management) | puppet enterprise
Jenkins | jenkins ci
CI/CD | ci cd | continuous integration | continuous delivery | continuous deployment
GitHub Actions
Git | version control | git version control
GitHub
GitLab
Bitbucket
Linux | unix | ubuntu | red hat | redhat | centos | rhel
Microsoft Windows Server | windows server
Serverless | aws lambda | lambda functions
Microservices | microservice
Nginx
Apache HTTP Server | apache web server
Prometheus
Grafana
Splunk
Datadog

[Software engineering practices]
Object-oriented programming | oop | object oriented programming | object-oriented design
Data structures | data structures and algorithms | algorithms
Software testing | unit testing | test automation | automated testing | integration testing
Selenium
JUnit
pytest
Agile | agile methodologies | agile methodology | scrum | kanban | sprint planning
Jira | atlassian jira
Confluence
System design | software architecture | distributed systems
Troubleshooting | debugging
API design | api development
Software development life cycle | sdlc

[IT, networking and security]
Networking | computer networking | tcp/ip | tcp ip | dns | dhcp | lan | wan | network administration
Cisco | cisco ios | ccna | ccnp
Active Directory
Cybersecurity | cyber security | information security | infosec | network security
Penetration testing | pen testing | ethical hacking
SIEM
Firewalls | firewall
Incident response
Vulnerability assessment | vulnerability management
Identity and access management | iam
Encryption | cryptography
Technical support | help desk | helpdesk | it support | desktop support
VMware | vsphere | virtualization
ServiceNow
ITIL

[Business software]
SAP | sap erp | sap s/4hana
Salesforce | salesforce crm | sfdc
Microsoft Dynamics | dynamics 365 | dynamics crm
Oracle PeopleSoft | peoplesoft
Workday
QuickBooks | intuit quickbooks
NetSuite | oracle netsuite
HubSpot
Microsoft Office | ms office | microsoft office suite | office 365 | microsoft 365
Microsoft Word | ms word | word processing
Microsoft PowerPoint | powerpoint | ms powerpoint
Microsoft Outlook | ms outlook
Microsoft Project | ms project
Microsoft SharePoint | sharepoint
Microsoft Visio | visio
Google Workspace | g suite | gsuite
Slack
Asana
Trello
CRM software | crm | customer relationship management
ERP software | erp | enterprise resource planning
Electronic health records | ehr | emr | electronic medical records | epic systems | cerner | meditech

[Design and media]
Figma
Adobe Photoshop | photoshop
Adobe Illustrator
Adobe InDesign | indesign
Adobe XD
Adobe Premiere Pro | premiere pro
Adobe After Effects | after effects
Adobe Creative Cloud | adobe creative suite | creative suite | creative cloud
Sketch (design tool) | sketch app
AutoCAD | autodesk autocad
SolidWorks | solid works
Revit | autodesk revit
Blender
Unity (game engine) | unity3d | unity 3d | unity engine
Unreal Engine
UX design | user experience | ux | ui/ux | ux/ui | user experience design
UI design | user interface design
Graphic design
Video editing
Wireframing | wireframes | prototyping
GIS | arcgis | esri arcgis | qgis | geographic information systems

[Business and domain skills]
Project management | project planning | project coordination | pmp
Product management | product roadmap | roadmapping
Program management
Stakeholder management | stakeholder engagement
Requirements gathering | requirements analysis | business requirements
Business analysis
Process improvement | continuous improvement | lean manufacturing | six sigma | lean six sigma | kaizen
Accounting | bookkeeping | general ledger | accounts payable | accounts receivable | reconciliations | reconciliation
Financial analysis | financial modeling | financial modelling | financial reporting | forecasting | budgeting
Auditing | audit | internal audit
Tax preparation | taxation | tax returns | tax compliance
Payroll
Sales | sales experience | b2b sales | inside sales | outside sales
Business development | lead generation | prospecting
Account management | client management
Customer service | customer support | client service | customer care
Marketing | digital marketing | marketing campaigns
Social media marketing | social media | social media management
Search engine optimization | seo | sem
Content writing | copywriting | content creation | technical writing
Market research
Supply chain management | supply chain | logistics | procurement | purchasing
Inventory management | inventory control
Operations management | business operations
Human resources | recruiting | recruitment | talent acquisition | onboarding
Training and development | employee training | coaching | mentoring
Contract negotiation | negotiation | negotiating
Compliance | regulatory compliance
Risk management | risk assessment
Quality assurance | quality control | qa
Data entry
Scheduling | calendar management
Event planning | event management
Teaching | curriculum development | lesson planning
Patient care | nursing | clinical care
Legal research | litigation
Mechanical engineering
Electrical engineering
Civil engineering
Manufacturing | production planning
Construction management

[Soft skills]
Communication | communication skills | verbal communication | written communication | interpersonal skills
Teamwork | team player | collaboration | cross-functional collaboration | team building
Leadership | team leadership | people management | supervision | staff supervision | supervising
Problem solving | problem-solving | critical thinking | analytical skills
Time management | organizational skills | prioritization | multitasking | multi-tasking
Attention to detail | detail-oriented | detail oriented
Public speaking | presentation skills
Adaptability | flexibility
Creativity | creative thinking
"""

# Skills whose names are ordinary words, letters or first names. They are
# matched case-sensitively, and in "list" mode only inside a list of skills
# (e.g. "Python, R, SQL" or "Java/Go"), never in a normal sentence.
#   mode "anywhere": the capitalised word anywhere   ("Excel", "React")
#   mode "list":     only between list separators    (", R," "/Go" "(C)")
# The third item lists extra regexes for qualified forms that are always
# safe to match ("R programming", "golang").
CASE_SENSITIVE_SKILLS = {
    "R": ("R", "list", [r"\bR\s+(?:programming|language)\b", r"\bRStudio\b"]),
    "C": ("C", "list", [r"\bC\s+(?:programming|language)\b", r"\bANSI C\b", r"\bC/C\+\+"]),
    "Go": ("Go", "list", [r"\b[Gg]olang\b", r"\bGo\s+(?:programming|language)\b"]),
    "Swift": ("Swift", "list", [r"\bSwiftUI\b", r"\bSwift\s+(?:programming|language)\b"]),
    "Ruby": ("Ruby", "list", [r"\bRuby\s+(?:programming|language)\b"]),
    "Julia": ("Julia", "list", [r"\bJulia\s+(?:programming|language)\b"]),
    "Rust": ("Rust", "anywhere", []),
    "Dart": ("Dart", "anywhere", []),
    "React.js": ("React", "anywhere", []),
    "Apache Spark": ("Spark", "list", []),
    "Microsoft Excel": ("Excel", "anywhere", []),
    "Microsoft Outlook": ("Outlook", "anywhere", []),
    "Machine learning": ("ML", "anywhere", []),
    "Human resources": ("HR", "list", []),
    "Electronic health records": ("Epic", "list", []),
    "Node.js": ("Node", "list", []),
    "REST APIs": ("REST", "anywhere", []),
    "Adobe Illustrator": ("Illustrator", "list", []),
}

# Categories whose skills count as "soft" skills. They are kept separate so
# they never dominate the hard-skill match.
SOFT_CATEGORIES = {"Soft skills"}
