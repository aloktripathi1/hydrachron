"""The relation vocabulary of the graph: time-bounded facts about people and organizations.

Each type maps to the Wikidata property TimeQA builds its questions from (``pid``). The pid is used only for
analysis slices and for loading the oracle graph; nothing at inference time reads a question's gold relation.
``kyc`` marks the relations a due-diligence analyst screens: roles, employers, boards, ownership, party membership.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RelType:
    name: str
    pid: str
    description: str
    subject: str = "Person"
    obj: str = "Organization"
    kyc: bool = False


RELATIONS: list[RelType] = [
    RelType("MEMBER_OF_TEAM", "P54", "played for a sports team or club (as a player)", "Person", "Team"),
    RelType("HELD_POSITION", "P39", "held a position, office or title (minister, MP, mayor, ambassador, bishop...)", "Person", "Position", kyc=True),
    RelType("EMPLOYED_BY", "P108", "worked for an employer (company, university, agency)", "Person", "Organization", kyc=True),
    RelType("EDUCATED_AT", "P69", "studied at a school or university", "Person", "School"),
    RelType("SPOUSE", "P26", "was married to", "Person", "Person", kyc=True),
    RelType("CHAIRED_BY", "P488", "the organization was chaired by this person", "Organization", "Person", kyc=True),
    RelType("OFFICIAL_NAME", "P1448", "the entity's official name during the period", "Organization", "Name"),
    RelType("MEMBER_OF", "P463", "was a member of an organization or association", "Person", "Organization", kyc=True),
    RelType("MEMBER_OF_PARTY", "P102", "was a member of a political party", "Person", "Party", kyc=True),
    RelType("OWNED_BY", "P127", "the entity was owned by", "Organization", "Organization", kyc=True),
    RelType("WORK_LOCATION", "P937", "worked in a place or city", "Person", "Place"),
    RelType("COACH_OF", "P6087", "was coach or manager of a sports team", "Person", "Team"),
    RelType("HEAD_COACH", "P286", "the team's head coach or manager was this person", "Team", "Person"),
    RelType("RESIDENCE", "P551", "lived in a place", "Person", "Place"),
    RelType("OPERATED_BY", "P137", "the entity was operated by", "Thing", "Organization", kyc=True),
    RelType("DIRECTED_BY", "P1037", "the organization's director or manager was this person", "Organization", "Person", kyc=True),
    RelType("HEAD_OF_GOVERNMENT", "P6", "the place's head of government (mayor, premier, prime minister) was this person", "Place", "Person", kyc=True),
    RelType("COUNTRY", "P17", "the entity belonged to or was located in a country", "Thing", "Country"),
    RelType("HERITAGE_DESIGNATION", "P1435", "the site's heritage designation", "Thing", "Designation"),
    RelType("COMMANDED_BY", "P4791", "the military unit was commanded by", "Organization", "Person"),
    RelType("CHESS_TITLE", "P2962", "the chess title conferred on the person", "Person", "Title"),
    RelType("CITIZENSHIP", "P27", "held citizenship of a country", "Person", "Country", kyc=True),
    RelType("PRESENTER", "P371", "the show was presented by", "Thing", "Person"),
    RelType("LOCATED_IN", "P276", "the entity was located at a place", "Thing", "Place"),
    RelType("OCCUPATION", "P106", "the person's occupation", "Person", "Occupation"),
    RelType("PARENT_ORGANIZATION", "P749", "the organization's parent organization", "Organization", "Organization", kyc=True),
    RelType("LEAGUE", "P118", "the team played in a league", "Team", "League"),
    RelType("ITEM_OPERATED", "P121", "equipment or item operated by the organization", "Organization", "Thing"),
    RelType("HEADQUARTERS", "P159", "the organization's headquarters location", "Organization", "Place", kyc=True),
    RelType("AFFILIATION", "P1416", "was affiliated with an organization", "Person", "Organization", kyc=True),
    RelType("AWARD", "P166", "received an award", "Person", "Award"),
    RelType("CAPITAL_OF", "P1376", "the place was the capital of", "Place", "Place"),
    RelType("MILITARY_RANK", "P410", "held a military rank", "Person", "Rank"),
    RelType("MANUFACTURER", "P176", "the item was manufactured by", "Thing", "Organization"),
    RelType("OCCUPANT", "P466", "the building or venue was occupied or used by", "Thing", "Organization"),
    RelType("SPORT", "P641", "participated in a sport", "Person", "Sport"),
    RelType("TERMINUS", "P559", "the route's terminus", "Thing", "Place"),
    RelType("CEO", "P169", "the company's chief executive officer was this person", "Organization", "Person", kyc=True),
    RelType("PUBLISHER", "P123", "the work was published by", "Thing", "Organization"),
    RelType("OFFICEHOLDER", "P1308", "the office was held by this person", "Position", "Person", kyc=True),
    RelType("HEAD_OF_STATE", "P35", "the country's head of state (president, monarch) was this person", "Place", "Person", kyc=True),
    RelType("HOME_VENUE", "P115", "the team's home venue", "Team", "Venue"),
    RelType("MILITARY_BRANCH", "P241", "served in a military branch", "Person", "Organization"),
    RelType("RECTOR", "P1075", "the institution's rector was this person", "Organization", "Person"),
    RelType("SIGNIFICANT_EVENT", "P793", "a significant event in the entity's history", "Thing", "Event"),
    RelType("BROADCASTER", "P449", "the show was originally broadcast by", "Thing", "Organization"),
    RelType("COUNTRY_OF_REGISTRY", "P8047", "the vessel's country of registry (flag)", "Thing", "Country"),
    RelType("NOTABLE_WORK", "P800", "a notable work by the person", "Person", "Work"),
    RelType("CAPITAL", "P36", "the place's capital city", "Place", "Place"),
    RelType("DETAINED_AT", "P2632", "was detained or imprisoned at", "Person", "Place", kyc=True),
    RelType("USE", "P366", "what the entity was used for", "Thing", "Use"),
    RelType("NAMED_AFTER", "P138", "the entity was named after", "Thing", "Thing"),
    RelType("EDITOR", "P98", "the publication's editor was this person", "Thing", "Person"),
    RelType("RECORD_LABEL", "P264", "the artist's record label", "Person", "Organization"),
    RelType("NAME", "P2561", "the entity's name during the period", "Thing", "Name"),
    RelType("REPLACED", "P1365", "the entity replaced or succeeded another", "Thing", "Thing"),
    RelType("NOBLE_TITLE", "P97", "held a noble title", "Person", "Title"),
    RelType("SHARES_BORDER_WITH", "P47", "the place shared a border with", "Place", "Place"),
    RelType("CREW_MEMBER_OF", "P5096", "was a crew member of a mission or vessel", "Person", "Thing"),
]

BY_NAME = {r.name: r for r in RELATIONS}
BY_PID = {r.pid: r for r in RELATIONS}
NAMES = [r.name for r in RELATIONS]


def catalog(short: bool = False) -> str:
    """One line per relation type, for prompts. ``short`` drops the subject/object types (the parser does not need them)."""
    if short:
        return "\n".join(f"- {r.name}: {r.description}" for r in RELATIONS)
    return "\n".join(f"- {r.name}: {r.description} ({r.subject} -> {r.obj})" for r in RELATIONS)


def schema() -> dict:
    """A SelfGraph schema covering the relation vocabulary. Types stay open (no max_count): stints are separate
    relations and end at their stated time, so nothing should supersede them implicitly."""
    return {
        "relations": [
            {"type": r.name, "description": r.description} for r in RELATIONS
        ],
    }
