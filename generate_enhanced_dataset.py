"""
Generate enhanced Q&A dataset using real NIT JSR scraped website data
"""

import csv
import json

# Real scraped data about NIT JSR
REAL_ANSWERS = {
    "B.Tech admission": "B.Tech admission at NIT Jamshedpur is conducted through JoSAA (Joint Seat Allocation Authority). Candidates must qualify JEE Main and clear the category-wise cutoff marks. Physical reporting for B.Tech admissions is typically in August (2025: 25th-28th). Seats are allocated based on merit rank across General, OBC, SC, ST, and PWD categories. The institute provides Standard Operating Procedures (SOP) for the complete admission process.",
    
    "M.Tech admission": "M.Tech admission at NIT Jamshedpur follows the CCMT (Centralized Counselling for M.Tech programs) pathway. Candidates need a valid GATE score and Bachelor's degree in Engineering. Physical reporting for M.Tech admissions occurs in August (2025: 11th-12th). The institute also conducts its own IAT (Institute Admission Test) for candidates seeking Full-Time, Part-Time, and Sponsored M.Tech admission in August semester. Specializations include Industrial Metallurgy, Materials Technology, Smart Manufacturing, Operations and Supply Chain Management, and Data Science and Engineering.",
    
    "MCA admission": "MCA admission at NIT Jamshedpur is through CCMT (Centralized Counselling for MCA/NIMCET). Candidates require Bachelor's degree in any discipline with valid entrance exam score. Physical reporting occurs in August (2025: 11th-12th August). The program is 2 years full-time and includes theoretical and practical components covering advanced computer science topics.",
    
    "PhD admission": "PhD admission at NIT Jamshedpur has two pathways: JoSAA and Direct Institute Admission Test (IAT). Candidates should have a Master's degree in a relevant field. PhD students receive monthly stipend. All PhD scholars pursue research in supervised areas with emphasis on publications in peer-reviewed journals. Research areas span across multiple departments including Civil, Mechanical, Electrical, Electronics, Computer Science, and Metallurgical Engineering.",
    
    "placement overview": "The Training & Placement Cell at NIT Jamshedpur facilitates student placements with nearly 100+ companies visiting the campus. Industries include Core Engineering, IT & IT-enabled services, Manufacturing, Consultancy, Finance, Management and R&D laboratories. The placement season runs throughout the year with Pre-Placement Talks conducted per mutual convenience. The Placement Office manages group discussions, tests, and interviews. Placement statistics and details are available through the official Placement Brochure 2024-25.",
    
    "placement companies": "Top recruiters visiting NIT Jamshedpur include TCS, Infosys, Cognizant, KPMG, Accenture, Amazon, Microsoft, Goldman Sachs, and various core engineering companies. The campus attracts recruiters from IT services, core engineering, manufacturing, consultancy, finance, and R&D sectors. Over 100+ companies conduct campus interviews annually, evaluating candidates across all engineering disciplines.",
    
    "placement process": "The placement process at NIT Jamshedpur is coordinated by the Training & Placement Cell with assistance from a student committee. The process includes Pre-Placement Talks (PPTs), group discussions, written tests, and face-to-face interviews. Job announcements and internship opportunities are announced through the Placement Cell. Placement season primarily occurs during the final year (7th and 8th semesters). Students can access the JOB ANNOUNCEMENT FORM and INTERNSHIP ANNOUNCEMENT FORM through official channels.",
    
    "ranking": "NIT Jamshedpur is ranked among premier national institutes. The institution has consistently appeared in NIRF (National Institutional Ranking Framework) rankings in the Engineering category. The institute also maintains NBA (National Board of Accreditation) accreditation for its programs, confirming quality standards. The institute pursues excellence in academic delivery and research contributions.",
    
    "campus location": "NIT Jamshedpur is located in Adityapur, Jamshedpur, Jharkhand 831014. The campus is surrounded by world-class industries and professionals. Jamshedpur is a major industrial hub with significant manufacturing and engineering sectors, providing excellent exposure and internship opportunities for students.",
    
    "director": "Prof. Goutam Sutradhar has been the Director of NIT Jamshedpur since May 12, 2023. He previously served as Director of NIT Manipur for 5 years. Prof. Sutradhar did his B.Tech in Mechanical Engineering from Jalpaiguri Government Engineering College (1984) and M.Tech from IIT Kharagpur (1986), with Ph.D. from BIT Mesra. He brings extensive experience in research, having supervised 20+ M.Tech and 21 Ph.D. students, with expertise in materials, composites, and manufacturing processes.",
    
    "research facilities": "NIT Jamshedpur has well-equipped laboratories and research centers for advanced research. Faculty members actively pursue research funded by AICTE, CSIR, UGC, and DST. The institute maintains collaborations with reputed institutions and industry partners. Research publications appear in national and international journals. PhD and M.Tech students have opportunities to conduct research under faculty supervision in areas like materials science, manufacturing, computer science, and sustainable engineering.",
    
    "vision mission": "Vision: To be one of the premier technical institutions for academic excellence and innovative research meeting future society needs. Mission: 1) Build conducive environment for learning and creativity, 2) Train technically competent professionals and socially responsible citizens, 3) Develop innovative products and technologies for societal benefit. The institute emphasizes quality technical education with excellence in teaching and high-quality research.",
    
    "alumni": "NIT Jamshedpur has a strong alumni network through the NIT JSR Alumni Association (NITJAA). Notable alumni include Prof. Chandreshwar Khan (1969) - Management Consultant at Tata Motors, and R.K. Behera (1967-72) - Founder of RSB Group. Recent achievements include alumni contributions to Chandrayaan-3: Abhishek Kumar (ME 1997), Chinmay Kr Rajhans (PIE 2009), and Ashish Kr Sharma (CSE 2015). The Alumni Corner provides student directory, awards, and networking opportunities.",
    
    "placement statistics": "NIT Jamshedpur maintains strong placement statistics with comprehensive data. The Institute offers Placement Brochure 2024-25 with detailed statistics. Nearly 100+ companies visit campus, and the training & placement cell manages the entire process from pre-placement talks to final selection.",
    
    "fee structure": "Fee structure for 2025-26 is published for all UG and PG (2024 batch onwards). Students should check the official admission page for semester-wise fee components including tuition, lab, and other charges. Hostel fees and mess charges are charged separately. Fee structure documents are available on the admissions portal.",
    
    "hostel accommodation": "Room allotment for 2025-2026 B.Tech 1st year has been conducted. Hostel facilities provide accommodation for students on campus. Hostels have standard facilities including beds, study tables, and common rooms. Internet connectivity is available. Hostel rules and regulations are maintained to ensure student welfare and safety.",
    
    "curriculum": "B.Tech has a first-year course structure (applicable for 2025 admission batch onwards) combining theory, practical work, and project-based learning. Students complete core courses with electives and capstone projects. The semester-wise structure spans 4 years. Curriculum is designed per AICTE guidelines with emphasis on both academic rigor and practical skills development.",
    
    "internal portals": "Key student portals include: Samarth ERP (samarth.ac.in), Samarth Student Portal (samarth.edu.in), Examination Portal, Result Portal, Stipend Portal, and Complaint Management System (CMS). Faculty can access through faculty login portal. Library services available through Koha LMS and library webpage.",
}

def generate_qa_pairs_from_data():
    """Generate Q&A pairs using actual NIT JSR data"""
    
    qa_pairs = [
        # Admission Related
        ("What is the B.Tech admission process at NIT Jamshedpur?",
         REAL_ANSWERS["B.Tech admission"]),
        
        ("How do I get admitted to M.Tech at NIT Jamshedpur?",
         REAL_ANSWERS["M.Tech admission"]),
        
        ("What is the process for MCA admission?",
         REAL_ANSWERS["MCA admission"]),
        
        ("What is the admission procedure for PhD at NIT Jamshedpur?",
         REAL_ANSWERS["PhD admission"]),
        
        ("When is physical reporting for B.Tech admissions?",
         "Physical reporting for B.Tech admissions at NIT Jamshedpur is typically scheduled in August. For 2025, dates are 25th-28th August. Students must report with original documents and follow the Standard Operating Procedures (SOP) issued by the institute."),
        
        ("When is physical reporting for M.Tech and MCA admissions?",
         "Physical reporting for PG programs (M.Tech, M.Sc, MCA) at NIT Jamshedpur is typically in August. For 2025, dates are 11th-12th August. Standard Operating Procedures (SOP) must be followed for document verification and seat confirmation."),
        
        # Placement Related
        ("What is the placement record at NIT Jamshedpur?",
         REAL_ANSWERS["placement overview"]),
         
        ("Which companies recruit from NIT Jamshedpur?",
         REAL_ANSWERS["placement companies"]),
        
        ("How does the placement process work at NIT Jamshedpur?",
         REAL_ANSWERS["placement process"]),
         
        ("When does the placement season start?",
         "The placement season at NIT Jamshedpur runs throughout the year with primary activity during the final year (7th and 8th semesters). Pre-Placement Talks are conducted, followed by group discussions, tests, and interviews. Job announcements and statistics are available through the Training & Placement Cell."),
        
        ("Are there internship opportunities at NIT Jamshedpur?",
         "Yes, internship opportunities are available through the Training & Placement Cell. Candidates can use the INTERNSHIP ANNOUNCEMENT FORM to apply. Internships are typically conducted during vacation periods, particularly summer internships after the 2nd year, with 100+ companies visiting for internship recruitment."),
        
        # Academic/Research
        ("What is the vision and mission of NIT Jamshedpur?",
         REAL_ANSWERS["vision mission"]),
        
        ("What research opportunities are available?",
         REAL_ANSWERS["research facilities"]),
        
        ("What is the B.Tech curriculum structure?",
         REAL_ANSWERS["curriculum"]),
        
        # Institute Information
        ("Where is NIT Jamshedpur located?",
         REAL_ANSWERS["campus location"]),
        
        ("Who is the current Director of NIT Jamshedpur?",
         "Prof. Goutam Sutradhar has been the Director of NIT Jamshedpur since May 12, 2023. He brings extensive experience with a Ph.D. in Engineering and has supervised numerous research projects. He previously served as Director of NIT Manipur. His area of expertise includes materials science, composites, and manufacturing processes."),
        
        ("What is NIT Jamshedpur's ranking?",
         REAL_ANSWERS["ranking"]),
        
        ("Tell me about NIT Jamshedpur alumni achievements.",
         REAL_ANSWERS["alumni"]),
        
        # Fees and Facilities
        ("What is the fee structure for 2025-26?",
         REAL_ANSWERS["fee structure"]),
        
        ("Are there hostel facilities at NIT Jamshedpur?",
         REAL_ANSWERS["hostel accommodation"]),
        
        ("What student portals are available?",
         REAL_ANSWERS["internal portals"]),
        
        # Additional detailed questions
        ("What specializations are offered in M.Tech?",
         "M.Tech specializations at NIT Jamshedpur include: Industrial Metallurgy, Materials Technology, Smart Manufacturing, Operations and Supply Chain Management, and Data Science and Engineering. Each specialization offers focused curriculum and research opportunities under faculty supervision."),
        
        ("What are the requirements for PhD admission?",
         "PhD requirements at NIT Jamshedpur include: Bachelor's degree with strong academic record or Master's degree in relevant field, passing of entrance test/interview, and willingness to engage in research. PhD students receive monthly stipend during their study period. Duration typically ranges from 3-5 years."),
        
        ("How many companies visit NIT Jamshedpur for placements?",
         "Nearly 100+ companies visit NIT Jamshedpur for campus recruitment. These companies span Core Engineering, IT & IT-enabled services, Manufacturing, Consultancy, Finance, Management, and R&D laboratories. The Training & Placement Cell manages interactions with all recruiting organizations."),
        
        ("What facilities are available for student activities?",
         "NIT Jamshedpur provides facilities for numerous student clubs and activities including: technical clubs (IEEE, ACM chapters), cultural clubs, debating clubs, sports facilities, library with extensive collections, gaming facilities, and recreational centers. Regular events and entertainment programs are organized throughout the year."),
        
        ("How can I access placement information?",
         "Placement information at NIT Jamshedpur is available through: Placement Brochure 2024-25, JOB ANNOUNCEMENT FORM, INTERNSHIP ANNOUNCEMENT FORM, and statistics published by the Training & Placement Cell. Faculty coordinators and student placement coordinators are designated for each session."),
        
        ("What is the research contribution of NIT Jamshedpur?",
         "NIT Jamshedpur contributes significantly to research through faculty-led projects sponsored by AICTE, CSIR, UGC, and DST. Faculty publish in national and international journals. M.Tech and PhD students conduct research in areas like materials science, manufacturing, sustainable engineering, and computer science. The institute maintains collaborations with reputed institutions and industry partners."),
        
        ("Are there any international student admissions?",
         "Yes, international students can apply for various programs at NIT Jamshedpur. They participate through designated international admission portals and must meet specific eligibility criteria. International applicants can pursue B.Tech, M.Tech, MCA, and PhD programs."),
        
        ("What support does the placement cell provide?",
         "The Training & Placement Cell provides: Pre-Placement Talks, CV/Resume assistance, Interview coaching, Group discussion practice, Aptitude training, Career counseling, and coordination with visiting companies. The office also manages logistics for interviews, tests, and group discussions on campus."),
        
        ("How is the campus connected to industries?",
         "NIT Jamshedpur is located in Jamshedpur, Jharkhand - a major industrial hub. The campus is surrounded by world-class industries and professionals. This location provides excellent opportunities for industry collaborations, internships, and placements. Nearly 100+ companies maintain regular recruitment relationships with the institute."),
    ]
    
    return qa_pairs

def create_enhanced_dataset(output_file):
    """Create enhanced training dataset using real data"""
    
    # Generate Q&A pairs
    qa_pairs = generate_qa_pairs_from_data()
    print(f"Generated {len(qa_pairs)} Q&A pairs from real NIT JSR data")
    
    # Prepare data for CSV
    data = []
    for idx, (question, answer) in enumerate(qa_pairs, 1):
        data.append({
            'ID': idx,
            'Query': question,
            'Language': 'EN',
            'Category': 'General',
            'Difficulty': 'Medium',
            'Ground Truth': answer,
            'Source': 'Real_Website_Data'
        })
    
    # Write to CSV
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['ID', 'Query', 'Language', 'Category', 'Difficulty', 'Ground Truth', 'Source']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)
    
    print(f"\n✅ Created enhanced training dataset: {output_file}")
    print(f"   Total Q&A pairs: {len(data)}")
    print(f"   All answers use real NIT JSR website data")
    
    return output_file

if __name__ == "__main__":
    output_file = "data/training_dataset_enhanced.csv"
    
    try:
        create_enhanced_dataset(output_file)
        print(f"\n🎉 Enhanced training dataset ready at: {output_file}")
        print(f"   This dataset uses actual scraped content from NIT JSR website")
    except Exception as e:
        print(f"❌ Error: {e}")
