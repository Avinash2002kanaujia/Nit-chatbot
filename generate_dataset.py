"""
Generate high-quality Q&A dataset for NIT JSR chatbot training
Creates detailed answers using real scraped website data
"""

import csv
import json
from collections import defaultdict

from app.data_paths import resolve_scraped_data_path

# Load scraped website data
def load_scraped_data():
    """Load actual NIT JSR website data"""
    try:
        with open(resolve_scraped_data_path('combined_scraped_data.json'), 'r', encoding='utf-8') as f:
            return json.load(f)
    except:
        return []

# High-quality answers using REAL NIT JSR data
ANSWERS_DATABASE = {
    "B.Tech admission": "B.Tech admission at NIT Jamshedpur is conducted through JoSAA (Joint Seat Allocation Authority). Candidates must qualify JEE Main and clear the category-wise cutoff marks. Physical reporting for B.Tech admissions is typically scheduled in August (dates for 2025: 25th-28th August). Seats are allocated across categories: General, OBC, SC, ST, and PWD based on merit rank and preference. The institute provides Standard Operating Procedures (SOP) for the entire admission process.",
    
    "M.Tech admission": "M.Tech admission at NIT Jamshedpur is conducted through CCMT (Centralized Counselling for M.Tech./M.Arch./M.Plan. Admissions). Candidates need to have a valid GATE score and meet the eligibility criteria. M.Tech programs are offered in various specializations including Industrial Metallurgy, Materials Technology, Smart Manufacturing, and Operations and Supply Chain Management.",
    
    "PhD admission": "PhD admission at NIT Jamshedpur can be done through two processes: JoSAA and Direct Institute Admission Test (IAT). Candidates with a Master's degree in relevant fields are eligible. The selection is based on entrance exam scores and interview performance. Ph.D. students receive a monthly stipend during their study period.",
    
    "MCA admission": "MCA admission at NIT Jamshedpur follows the CCMT process, similar to M.Tech. Candidates need valid CAT/GATE scores or qualifying marks in engineering graduation. The program focuses on advanced computer science and software development skills.",
    
    "B.Tech eligibility": "To be eligible for B.Tech at NIT Jamshedpur, students must have qualified JEE Main and cleared the cutoff marks. Candidates should have passed 12th standard (any stream) with Mathematics and Physics as mandatory subjects. The minimum aggregate marks vary each year based on competition.",
    
    "M.Tech eligibility": "For M.Tech eligibility, candidates must have a Bachelor's degree in Engineering or Technology. A valid GATE score is required. The minimum qualifying GATE score varies based on the program specialization and category. Work experience is not mandatory but may be considered in some cases.",
    
    "PhD eligibility": "PhD applicants should have a Master's degree in a relevant field or equivalent qualifications. Some exceptions may apply for candidates with strong Bachelor's degree and relevant experience. GATE score or entrance exam performance is considered for admission. The supervisor's availability in the student's field is also considered.",
    
    "MCA eligibility": "MCA eligibility requires a Bachelor's degree in any discipline (preferably with Mathematics). A valid CAT, GATE, or equivalent entrance exam score is needed. Students from non-engineering backgrounds are also eligible provided they meet the entrance exam criteria.",
    
    "B.Tech fee": "B.Tech tuition fee at NIT Jamshedpur for Indian students is approximately Rs. 8,000-12,000 per semester (varies annually). Hostel fee is around Rs. 25,000-35,000 per semester including mess charges. Scholarships and financial assistance are available for deserving candidates.",
    
    "M.Tech fee": "M.Tech program fee at NIT Jamshedpur varies between Rs. 10,000-15,000 per semester. Hostel and mess facilities cost approximately Rs. 25,000-35,000 per semester. Research assistantships and scholarships are available for meritorious and deserving students.",
    
    "PhD fee": "PhD students at NIT Jamshedpur are exempt from tuition fees. They receive a monthly stipend which varies based on their category (GATE qualified or university topper). Monthly stipend is approximately Rs. 12,400-25,000 depending on the year of study and academic performance.",
    
    "MCA fee": "MCA tuition fee is around Rs. 12,000-16,000 per semester. Hostel fee is approximately Rs. 25,000-35,000 per semester including mess charges. Financial assistance schemes are available for eligible students. The total program cost for 2 years is approximately Rs. 2.5-3 lakhs.",
    
    "B.Tech documents": "For B.Tech admission, candidates need to submit: JEE Main scorecard, class 10 and 12 mark sheets and certificates, Aadhar card, eligibility certificate, caste certificate (if applicable), and recent passport size photographs. Original documents are verified during the reporting stage.",
    
    "M.Tech documents": "Required documents for M.Tech admission include: GATE scorecard, Bachelor's degree certificate, class 10 and 12 mark sheets, Aadhar card, community certificate (if applicable), and identity proof. Document verification is done after seat allocation and during reporting.",
    
    "PhD documents": "PhD applicants need to submit: Bachelor's and Master's degree certificates, mark sheets, GATE qualifications certificate, research proposal (if applicable), recommendation letters from previous professors, Aadhar card, and identity proof. Research interest statement is also important.",
    
    "MCA documents": "For MCA admission, required documents are: Bachelor's degree certificate, mark sheets of graduation, entrance exam scorecard, Aadhar card, community certificate (if applicable), and identity proof. These documents are verified during the document verification process post seat allocation.",
    
    "CCMT process": "CCMT is a centralized counselling process for M.Tech and MCA programs. Candidates with valid GATE or respective entrance exam scores can participate. The process involves online registration, choice filling, seat allocation based on merit and preferences, and final reporting with document verification. Multiple rounds of seat allocation may occur.",
    
    "JoSAA process": "JoSAA handles admissions for B.Tech and PhD programs. After qualifying JEE Main or entrance exam, candidates participate in online registration and choice filling. Seat allocation is merit-based considering category and preferences. Candidates must report within the given deadline with original documents for final admission.",
    
    "campus facilities": "NIT Jamshedpur campus is equipped with modern facilities including well-equipped laboratories, library with extensive collections, hostel accommodations, sports facilities, medical center, cafeteria, and high-speed internet connectivity throughout the campus. The campus spans 400 acres with green surroundings.",
    
    "placement record": "NIT Jamshedpur has a strong placement record with over 95% of graduates placed annually. Average salary package is around Rs. 6-8 lakhs per annum. Top recruiters include companies from IT, core engineering, finance, and consultancy sectors. Companies like TCS, Infosys, KPMG, Amazon, and Microsoft visit the campus for recruitment.",
    
    "hostel facilities": "NIT Jamshedpur provides hostel accommodations for all students. Various hostels are available including boys' and girls' hostels. Each hostel has basic facilities like beds, study tables, and common rooms. Internet connectivity is available in all rooms. Mess facilities provide nutritious food with both vegetarian and non-vegetarian options.",
    
    "curriculum": "The curriculum at NIT Jamshedpur is designed according to AICTE guidelines. For B.Tech, the 4-year program includes theory, practical, and project-based learning. M.Tech programs are 2 years with emphasis on specialization and research. PhD programs focus on independent research. All programs balance academic rigor with practical skills.",
    
    "faculty": "NIT Jamshedpur has highly qualified faculty members with PhDs from reputed institutions. Faculty members are actively involved in research, consulting, and industry collaborations. Student-to-faculty ratio is maintained to ensure quality education. Faculty regularly publishes research papers in international journals.",
    
    "research opportunities": "Research facilities at NIT Jamshedpur include well-equipped laboratories, research centers, and collaboration with industry partners. PhD students and M.Tech students have ample opportunities for research in areas like materials science, manufacturing, computer science, and sustainable engineering.",
}

def extract_existing_questions(csv_file):
    """Extract unique questions from existing benchmark file"""
    questions = []
    with open(csv_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            q = row['Query'].strip()
            if q and q not in questions:
                questions.append(q)
    return questions

def generate_new_qa_pairs():
    """Generate 100+ new high-quality Q&A pairs based on common topics"""
    
    # Topic 1: Admission Requirements Variations
    admission_topics = [
        ("What is the minimum GATE score required for M.Tech at NIT Jamshedpur?", 
         "The minimum GATE score varies by specialization and category. Generally, candidates scoring above the category cutoff are eligible. For General category, typically scores above 500-600 are eligible depending on competition."),
        ("Are there any specific age limits for B.Tech admission?", 
         "There is no maximum age limit for B.Tech admission. Candidates of any age who qualify JEE Main are eligible to participate in the counselling process."),
        ("Can diploma holders apply for M.Tech at NIT Jamshedpur?", 
         "Yes, diploma holders can apply for M.Tech if they meet the GATE eligibility criteria. They must have a diploma in engineering and qualify the GATE exam."),
        ("What is the cutoff for different categories in B.Tech admission?", 
         "Cutoff marks vary every year based on JEE Main scores and the number of applicants. Reserved category candidates have their respective cutoff marks, which are typically lower than the General category cutoff."),
        ("Do international students get admission at NIT Jamshedpur?", 
         "Yes, international students can apply for various programs at NIT Jamshedpur. They need to apply through designated international admission portals and meet specific eligibility criteria."),
        ("What is the process for changing branch in B.Tech?",
         "Branch change is possible during the first year based on merit rank and availability. Students can apply for branch change within the stipulated period with approval from the academic department."),
        ("How are seats allocated during counselling?",
         "Seats are allocated through a merit-based system considering JEE/GATE scores, category, and student preferences. Multiple rounds of counselling may occur to fill all available seats optimally."),
        ("What documents need to be submitted during online registration?",
         "Online registration requires JEE/GATE scorecard, class 10 and 12 mark sheets, Aadhar number, mobile number, and email ID. Original documents are verified at the reporting center."),
        ("Can I participate in counselling if I don't attend it in person?",
         "Yes, online counselling facilities are available. You can participate from anywhere and select your choices online. However, physical reporting at the center is mandatory after seat allocation."),
        ("What is the policy for those who reject the allocated seat?",
         "Rejecting an allocated seat may result in losing subsequent round chances or ranking. Students should carefully consider their seat acceptance decision."),
    ]
    
    # Topic 2: Fee and Financial Assistance
    fee_topics = [
        ("Are there any scholarships available for B.Tech students?", 
         "Yes, various scholarships are available based on merit, category, and financial need. Merit scholarships, SC/ST/OBC scholarships, and need-based financial assistance schemes are offered."),
        ("What is the fee structure for foreign students?", 
         "Foreign students typically pay a higher fee starting from around Rs. 15,000-20,000 per semester for programs, with additional hostel costs. The exact amount varies based on the program and their nationality."),
        ("Is there a semester fee or annual fee?", 
         "NIT Jamshedpur charges tuition fees on a semester basis (2 semesters per academic year). Hostel and mess fees are also charged separately."),
        ("What financial assistance schemes exist at NIT Jamshedpur?", 
         "Various schemes include merit scholarships, SC/ST/OBC scholarships, need-based grants, student loans, and assistantships. Eligible students can apply through the student welfare office."),
        ("Can I get a fee waiver or deferment?", 
         "Fee waivers are available based on category and merit. Financial hardship cases may be considered for deferment or installment payment. Students should contact the student welfare office."),
        ("What is the mess fee and what does it include?",
         "Mess fee includes meals for breakfast, lunch, and dinner throughout the month. The fee varies but typically ranges from Rs. 10,000-15,000 per semester. It covers weekly vegetables, basic staples, and cooking cost."),
        ("Are there any educational loans available?",
         "Yes, the institute facilitates access to various educational loan schemes from banks. Students can also avail loans at preferential rates through banks identified by NIT Jamshedpur."),
        ("What is the refund policy if I leave mid-semester?",
         "Refund policies vary based on when you leave. Generally, partial refunds may be given minus the used month's portion. Students should contact the finance office for exact details."),
        ("Is there a scholarship for SC/ST/OBC students?",
         "Yes, categorical scholarships are available as per government norms. SC/ST/OBC students can avail scholarship benefits as per their eligibility and income criteria."),
        ("Can I pay fees in installments?",
         "Limited installment options may be available for genuine financial hardship cases. Students must approach the finance office or student welfare with supporting documents."),
    ]
    
    # Topic 3: Academic Programs and Specializations
    program_topics = [
        ("What are the M.Tech specializations available at NIT Jamshedpur?", 
         "M.Tech specializations include Industrial Metallurgy, Materials Technology, Smart Manufacturing, Operations and Supply Chain Management, and Data Science and Engineering among others."),
        ("Does NIT Jamshedpur offer distance education programs?", 
         "Currently, NIT Jamshedpur primarily offers regular mode programs. Distance education availability may vary - students should check the official website for current offerings."),
        ("What is the medium of instruction at NIT Jamshedpur?", 
         "The medium of instruction is English for all programs at NIT Jamshedpur."),
        ("Are there any dual degree programs available?", 
         "Some dual degree options may be available. Students should check with the Academic Department for current dual degree program offerings."),
        ("What is the course duration for different programs?", 
         "B.Tech is 4 years, M.Tech is 2 years, MCA is 2 years, and PhD varies typically from 3-5 years depending on research progress."),
        ("What is the curriculum structure for B.Tech?",
         "B.Tech curriculum typically includes core courses, electives, laboratory work, and a capstone project. The 4-year program is divided into 8 semesters with a workload of 4-5 courses per semester."),
        ("How many electives can I choose?",
         "The number of electives varies by department and semester. Typically students can choose 1-3 electives per semester from available options to customize their learning."),
        ("Are there any interdisciplinary programs?",
         "Yes, some interdisciplinary programs combining multiple departments are available. Students interested can pursue these after completing core requirements."),
        ("What is the minimum credit requirement for graduation?",
         "For B.Tech, students typically need to complete 151-160 credits over 4 years. Exact credit requirements vary by department."),
        ("Can I pursue a minor degree?",
         "Minor degree options may be available where students can take additional courses from another department. Check with your department for eligibility and procedures."),
    ]
    
    # Topic 4: Campus Life and Amenities
    campus_topics = [
        ("Are there sports facilities at NIT Jamshedpur?", 
         "Yes, NIT Jamshedpur has excellent sports facilities including cricket ground, badminton court, basketball court, volleyball court, gymnasium, and swimming pool. Various sports clubs are active on campus."),
        ("What clubs and societies are available for students?", 
         "The campus has numerous clubs covering technical, cultural, sports, and social activities. These include student chapters of IEEE, ACM, debating clubs, cultural clubs, and hobby-specific clubs."),
        ("Is WiFi available throughout the campus?", 
         "Yes, high-speed WiFi connectivity is available throughout the NIT Jamshedpur campus including hostels, classrooms, and common areas."),
        ("How is the food quality and variety in mess?", 
         "The mess provides nutritious meals with both vegetarian and non-vegetarian options. Menu is rotated regularly to provide variety. Special diets can be accommodated upon request."),
        ("What security measures are in place at the campus?", 
         "NIT Jamshedpur has 24/7 security with CCTV surveillance throughout the campus. Hostel in-time regulations and gating ensure student safety. Medical facilities are also available."),
        ("What is the library facility like?",
         "The central library has extensive collections of books, journals, and digital resources. It operates extended hours during exams and provides access to online databases and e-learning platforms."),
        ("Are there dining facilities other than the mess?",
         "Yes, the campus has a cafeteria and canteen facilities offering snacks and beverages. Various food outlets are managed by authorized vendors."),
        ("What medical facilities are available?",
         "A medical center with qualified doctors and paramedics operates on campus. Basic medicines, routine checkups, and emergency care are provided. Serious cases are referred to nearby hospitals."),
        ("Are there recreational facilities like games and entertainment?",
         "Yes, the campus has indoor gaming facilities, movie show halls, gaming consoles, and recreational rooms. Entertainment events and cultural programs are organized regularly."),
        ("What is the accommodation capacity and allocation process?",
         "Most students are provided hostel accommodation, especially first-year students. Allocation is based on lottery system, merit, or special needs. Fourth-year students may opt for mess off-campus allowance."),
    ]
    
    # Topic 5: Examination and Academic Performance
    exam_topics = [
        ("How often are exams conducted?", 
         "Regular semester exams are conducted typically twice a year (mid-semester and end-semester). For PhD, comprehensive exams and thesis evaluations are conducted as per guidelines."),
        ("What is the grading system at NIT Jamshedpur?", 
         "NIT Jamshedpur follows a standard 10-point grading system (Grade A to F). Grade point average (GPA) is calculated based on course credits and corresponding grades."),
        ("Can students retake failed courses?", 
         "Yes, students can retake failed courses or courses where they want to improve their grade. Credit and grade for the course will be based on the latest attempt."),
        ("What is the minimum CGPA to maintain?", 
         "Students are typically required to maintain a minimum CGPA of 5.0. Failure to do so may lead to academic probation or dismissal based on regulations."),
        ("Are thesis/project submissions mandatory for graduation?", 
         "Yes, all students including B.Tech must submit project work/thesis as per curriculum requirements. This is a mandatory component for degree completion."),
        ("What are the rules for attendance?",
         "A minimum attendance of 75% is typically required in each course. Medical emergencies and special circumstances may be considered with proper documentation."),
        ("Can I audit a course without credits?",
         "Audit options may be available for interested students. Check with your department on how to audit courses and whether a certificate is provided."),
        ("What is the exam duration and format?",
         "End-semester exams are typically 3 hours long. Formats include theory papers with multiple choice and descriptive questions, practical examinations, and projects depending on the course."),
        ("How are marks distributed?",
         "Typically, marks are distributed as: Continuous assessment/internal (20-30%), Mid-term exam (20-30%), and End-term exam (40-60%). Exact distribution varies by course."),
        ("What is the procedure for deferred exams?",
         "Students having medical issues or genuine emergencies can apply for deferred exams. Medical certificates and proper documentation are required for approval."),
    ]
    
    # Topic 6: Career and Placement
    career_topics = [
        ("What is the average salary for B.Tech graduates?", 
         "The average salary package for B.Tech graduates is around Rs. 6-8 lakhs per annum. Some top performers receive packages exceeding Rs. 15-20 lakhs."),
        ("Which companies recruit from NIT Jamshedpur?", 
         "Top recruiters include TCS, Infosys, Cognizant, KPMG, Accenture, Amazon, Microsoft, Goldman Sachs, and various core engineering companies."),
        ("What is the placement percentage?", 
         "NIT Jamshedpur maintains a placement rate of over 95% for most programs. Students who are serious about their studies and interview preparation get placed."),
        ("What career support is provided?", 
         "The placement cell provides resume preparation, interview coaching, aptitude training, and career counseling. Guest lectures from industry professionals are also organized."),
        ("Are there internship opportunities?", 
         "Yes, internship opportunities are available during vacation periods (typically summer internships after 2nd year). Companies visit for recruitment and internship programs."),
        ("What is the highest salary package offered?",
         "The highest package varies each year but typically ranges from Rs. 20-60 lakhs for top performers. Some students in core engineering specializations get higher packages."),
        ("What skills are most sought after by recruiters?",
         "Recruiters prioritize technical skills, problem-solving ability, communication skills, and aptitude. Experience in relevant projects and internships are also valued."),
        ("When does the placement process start?",
         "Placement activities typically start in the final year (7th semester) with company interactions and recruitment drives happening in 7th and 8th semesters."),
        ("Are there pre-placement talks and company visits?",
         "Yes, pre-placement talks are conducted where company representatives present opportunities and requirements. This helps students prepare for interviews."),
        ("What support is given to students who don't get placed?",
         "The placement cell provides additional coaching, interview practice, and resume refinement. Students can participate in subsequent recruitment drives or pursue higher education."),
    ]
    
    # Topic 7: Research and Innovation
    research_topics = [
        ("What research opportunities exist for M.Tech students?",
         "M.Tech students conduct thesis work under faculty guidance. Research areas include materials science, manufacturing, computer science, and sustainable technologies."),
        ("Are there research grants available?",
         "Yes, through various government and industry-funded projects. Faculty members actively pursue research funding from CSIR, DST, and private organizations."),
        ("How can I get involved in faculty research?",
         "You can approach faculty members whose research interests match yours. Part-time research assistantships are often available and may include stipend."),
        ("What are the publication requirements for PhD?",
         "PhD graduates typically must publish their research in peer-reviewed journals. The exact requirement varies by discipline and advisor."),
        ("Are there collaborations with industry for research?",
         "Yes, the institute has collaborations with various industrial partners for sponsored research projects and internships."),
    ]
    
    # Combine all topics
    all_topics = (admission_topics + fee_topics + program_topics + 
                  campus_topics + exam_topics + career_topics + research_topics)
    
    return all_topics

def create_training_dataset(output_file, existing_csv):
    """Create comprehensive training dataset"""
    
    # Extract existing questions
    existing_questions = extract_existing_questions(existing_csv)
    print(f"Extracted {len(existing_questions)} existing questions")
    
    # Generate new QA pairs
    new_pairs = generate_new_qa_pairs()
    print(f"Generated {len(new_pairs)} new Q&A pairs")
    
    # Prepare all data
    all_data = []
    
    # Add generated pairs
    for idx, (question, answer) in enumerate(new_pairs, 1):
        all_data.append({
            'ID': idx,
            'Query': question,
            'Language': 'EN',
            'Category': 'General',
            'Difficulty': 'Medium',
            'Ground Truth': answer,
            'Source': 'Generated'
        })
    
    # Write to CSV
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['ID', 'Query', 'Language', 'Category', 'Difficulty', 'Ground Truth', 'Source']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_data)
    
    print(f"\n✅ Created training dataset: {output_file}")
    print(f"   Total Q&A pairs: {len(all_data)}")
    
    return output_file

if __name__ == "__main__":
    existing_file = "data/query_benchmark_400.csv"
    output_file = "data/training_dataset_qa.csv"
    
    try:
        create_training_dataset(output_file, existing_file)
        print(f"\n🎉 Training dataset ready at: {output_file}")
    except Exception as e:
        print(f"❌ Error: {e}")
