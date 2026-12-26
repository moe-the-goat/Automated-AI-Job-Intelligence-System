"""Verified local employer routes. A domain alone never establishes an opening."""

# Only fill a missing workbook address. Human edits always take precedence.
BOARDS = {
    "AIPilot Software, Inc.": "https://www.vita.ps/careers",
    "حساباتي - Hesabate": "https://hesabate.hesabate.com/jobs",
    "MMS Software Solutions": "https://hesabate.hesabate.com/jobs",
    "Alameen Technologies": "https://alameentech.com/en/careers",
    "ERPMax Solutions": "https://www.erpmaxsolutions.com/jobs",
    "Logitude PS": "https://www.logitudeworld.com/careers/",
    "Endeavor": "https://www.endeavorpal.com/careers/",
    "Radix Technologies": "https://radixtechs.com/careers/",
    "ProgmiX": "https://progmix.dev/join-the-team",
    # Official hiring destinations. Availability must be rechecked at collection.
    "IConnect Technologies": "https://www.iconnect-tech.com/home/careers",
    "Fratello Software House": "https://career.fratello-holding.com/",
}

# Hosted employer profiles belong to the shared Jobs.ps request budget.
# These are neither direct application links nor evidence of an opening.
HOSTED = {
    "Quartz Technologies (QTZ)": "https://www.jobs.ps/en/employers/quartz-technologies",
    "STS Plus": "https://www.jobs.ps/en/employers/9409-sts",
    "Axizo Investment": "https://www.jobs.ps/employers/10884-axizo-investment",
    "Codytek Software Solutions": "https://www.jobs.ps/employers/9f42eb4fe208e083966371763976f651",
    "FAST Middle East": "https://www.jobs.ps/en/employers/180418015003-5ad67a1bc89f0-fast-middle-east",
    "NetZone Technology - نت زون": "https://www.jobs.ps/employers/netzone",
    "Quizplus": "https://www.jobs.ps/en/employers/quizplus",
    "Universe Telecom": "https://www.jobs.ps/en/employers/universe-telecom",
    "Safarway": "https://www.jobs.ps/en/employers/safarway",
    "IConnect Technologies": "https://www.jobs.ps/en/employers/iconnect-tech",
    "Fratello Software House": "https://www.jobs.ps/en/employers/180909120112-5b94e15865110-fratello-software-house",
    "ULTIMIT Company": "https://www.jobs.ps/employers/ultimitat",
    "InterTech": "https://www.jobs.ps/employers/intertech",
    "Experts Turnkey Solutions": "https://www.jobs.ps/en/employers/experts",
    "Safad": "https://www.jobs.ps/en/employers/safad-engineering",
    "iVAS Communications Ltd.": "https://www.jobs.ps/en/employers/ivas",
    "iNET Solutions Ltd.": "https://www.jobs.ps/en/employers/inet-solutions",
    "Global Tec.": "https://www.jobs.ps/en/employers/globaltec",
    "Endeavor": "https://www.jobs.ps/en/employers/8835-endeavor-pal",
    "Radix Technologies": "https://www.jobs.ps/en/employers/e32fb8f715bce3c130d351c891cd0b95",
    "ProgmiX": "https://www.jobs.ps/en/employers/progmix",
    "Logitude PS": "https://www.jobs.ps/en/employers/logitudeworld",
    "EXALT Technologies Ltd.": "https://www.jobs.ps/en/employers/exalt-technologies",
}

# Only accept matching hiring organizations on a profile's detail pages.
PROFILE_NAMES = {
    "Endeavor": ("Endeavor Pal",),
    "Logitude PS": ("Logitude World",),
    "EXALT Technologies Ltd.": ("Exalt Technologies", "EXALT Technologies Ltd - إكزولت للتكنولوجيا"),
    "ULTIMIT Company": ("ULTIMIT Advanced Turnkey Solutions",),
    "InterTech": ("Intertech Co.",),
    "Experts Turnkey Solutions": ("Experts TurnKey Solution",),
    "Safad": ("Safad Engineering and Electronics LTD",),
    "iVAS Communications Ltd.": ("iVAS Comminications & Infotech",),
    "Global Tec.": ("Global Tec for Computer and Training",),
    "Quartz Technologies (QTZ)": ("Quartz Technologies", "شركة كوارتز تكنولوجيز"),
    "Codytek Software Solutions": ("CodyTek",),
    "NetZone Technology - نت زون": ("NetZone", "NetZone - شركة نت زون للتكنولوجيا", "شركة نت زون للتكنولوجيا"),
    "Safarway": ("شركة سفرWay",),
    "Future Information Systems - FIS": ("FIS Technologies",),
    "Inab Technologies": ("عنب لتكنولوجيا المعلومات",),
    "MONGID | Software House": ("MONGID",),
    "SmartWeb.me": ("Smart Web",),
}

ADDITIONS = {
    "Mediflex Cloud": "https://mediflex.cloud/en/career",
    "Unicoders": "https://unicoders.io/careers",
    "Super Code": "https://www.supercode.ps/en/jobs",
    "Klinico": "https://www.klinico.co/careers",
    "Krioza": "https://www.krioza.com/jobs",
    "Astra": "https://jobs.astra.ps/careers/",
    "Ooredoo Palestine": "https://ooredoo.sniperhire.net/palestine?language=en",
    "Palaid": "https://www.palaid.ps/careers",
}

# Employer-published hosts which were dormant or unavailable during review.
# Search just one at a time. Never count these as working careers pages.
WATCH = {
    "Bee Web": "www.beeweb.one",
    "Nvoke Software": "www.nvoke.io",
    "Extratechs": "extratechs.io",
    "EzPilot": "www.ezpilot.me",
    "Ghaim Technology Solutions - GTS": "gtsinc.ps",
    "Madad Technology": "www.madadtech.com",
    "Reform Agency": "www.reformadv.com",
}

# Strict host allowlist for bilingual discovery. Never feed a homepage,
# generic recruiting page, or speculative application to the scorer.
DISCOVERY = {
    "AIPilot Software, Inc.": "www.vita.ps",
    "Kryptonic": "kryptonic.io",
    "شركة المشرف للبرمجيات وتكنولوجيا المعلومات": "mushrief.com",
    "Auxilium Technology": "auxiliumps.com",
    "DentoSoft": "www.dentosoft.net",
    "Endeavor": "www.endeavorpal.com",
    "ERP Smart Financial & Business Solutions": "erpsmart.ps",
    "Global Tec.": "globaltec.ps",
    "Lydea": "lydea.me",
    "OppoTrain": "oppotrain.com",
    "Radix Technologies": "radixtechs.com",
    "Swift | سويفت": "swift.ps",
    "Xario Technologies": "www.xariotech.com",
    "Xngage": "www.xngage.com",
    "Accelution Advisory Ltd.": "accelutionadvisory.com",
    "AGILE For Software Development": "agile.ps",
    "Al Andalus Software Development": "asd.ps",
    "AL-Ghassan Information Systems": "alghassan.ps",
    "Advice Technologies": "advice.ps",
    "Art Technologies": "arttech.ps",
    "Azr Technologies": "www.azrtechs.com",
    "Blue Ltd.": "blue.me",
    "Chameleon Solutions": "www.chameleon.ps",
    "CYSTACK": "cystack.ps",
    "Corals LLC": "www.corals.io",
    "Dimensions Infotech": "dimensions-infotech.com",
    "Entities Software & Technology": "www.entities.ps",
    "EXALT Technologies Ltd.": "exalt.ps",
    "Excellent Systems": "excellent.ps",
    "Experts Turnkey Solutions": "www.experts.ps",
    "FALAK Turnkey Solutions": "falak-solutions.com",
    "Go Global - ERM business development, Consultancy and Training": "goglobal360.com",
    "InterTech": "www.intertech.ps",
    "iNET Solutions Ltd.": "i-net.ps",
    "iVAS Communications Ltd.": "ivas.ps",
    "PalTech Hub": "paltechhub.com",
    "ProgmiX": "progmix.dev",
    "Safad": "www.safad.com",
    "Sync Technologies": "sync-techno.com",
    "ULTIMIT Company": "ultimitats.com",
    "Zone Technologies LTD": "zone.ps",
    "525K": "525k.io",
    "Peony Technologies": "www.peony-technologies.com",
    "OliveryApp": "website.olivery.app",
    "Titan Shield": "titanshield.ps",
}
