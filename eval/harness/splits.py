"""Incident-window grouped splits for the tool-policy Harness."""

from __future__ import annotations

from dataclasses import dataclass

from eval.harness.incident_env import IncidentEpisode


@dataclass(frozen=True)
class EpisodeSplit:
    name: str
    train: list[IncidentEpisode]
    test: list[IncidentEpisode]


def group_episodes_by_incident(
    episodes: list[IncidentEpisode],
) -> dict[str, list[IncidentEpisode]]:
    """Group cases by incident window; never split one window across folds."""
    groups: dict[str, list[IncidentEpisode]] = {}
    for episode in episodes:
        groups.setdefault(episode.case.incident_id, []).append(episode)
    return {
        incident_id: sorted(items, key=lambda item: item.case.id)
        for incident_id, items in sorted(groups.items())
    }


def validate_grouped_split(split: EpisodeSplit) -> None:
    """Fail fast if a split leaks an incident window or case across train/test."""
    train_incidents = {episode.case.incident_id for episode in split.train}
    test_incidents = {episode.case.incident_id for episode in split.test}
    overlap = train_incidents & test_incidents
    if overlap:
        raise ValueError(
            f"Split {split.name} leaks incident windows across train/test: {sorted(overlap)}"
        )
    train_cases = {episode.case.id for episode in split.train}
    test_cases = {episode.case.id for episode in split.test}
    duplicate_cases = train_cases & test_cases
    if duplicate_cases:
        raise ValueError(
            f"Split {split.name} duplicates cases across train/test: {sorted(duplicate_cases)}"
        )


def leave_one_incident_out(episodes: list[IncidentEpisode]) -> list[EpisodeSplit]:
    """Build leave-one-incident-out folds, deterministic by incident_id."""
    groups = group_episodes_by_incident(episodes)
    splits: list[EpisodeSplit] = []
    for test_incident, test_episodes in groups.items():
        train = [
            episode
            for incident, items in groups.items()
            if incident != test_incident
            for episode in items
        ]
        split = EpisodeSplit(
            name=f"test:{test_incident}",
            train=train,
            test=list(test_episodes),
        )
        validate_grouped_split(split)
        splits.append(split)
    return splits
