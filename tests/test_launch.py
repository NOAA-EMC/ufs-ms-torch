"""Forecast ranks from torchrun or an MPI launcher (``ufs_mpas_ccpp.distributed.launch_world``)."""
import pytest

from ufs_mpas_ccpp.distributed import launch_world

RENDEZVOUS = {"MASTER_ADDR": "node0", "MASTER_PORT": "29500"}


def test_one_process_without_a_launcher():
    environ = {}
    assert launch_world(environ) == 1
    assert environ == {}


def test_torchrun_variables_come_first():
    environ = {"WORLD_SIZE": "4", "RANK": "2", "LOCAL_RANK": "2", "PMI_SIZE": "8", "PMI_RANK": "5",
               "PMI_LOCAL_RANK": "1", **RENDEZVOUS}
    assert launch_world(environ) == 4
    assert (environ["RANK"], environ["LOCAL_RANK"]) == ("2", "2")


@pytest.mark.parametrize("size,rank,local", [("PMI_SIZE", "PMI_RANK", "PMI_LOCAL_RANK"),
                                             ("OMPI_COMM_WORLD_SIZE", "OMPI_COMM_WORLD_RANK",
                                              "OMPI_COMM_WORLD_LOCAL_RANK")])
def test_mpi_launcher_ranks_are_adopted(size, rank, local):
    environ = {size: "12", rank: "7", local: "3", **RENDEZVOUS}
    assert launch_world(environ) == 12
    assert (environ["WORLD_SIZE"], environ["RANK"], environ["LOCAL_RANK"]) == ("12", "7", "3")


def test_a_single_mpi_rank_is_one_process():
    environ = {"PMI_SIZE": "1", "PMI_RANK": "0", "PMI_LOCAL_RANK": "0"}
    assert launch_world(environ) == 1
    assert "WORLD_SIZE" not in environ


def test_mpi_ranks_without_a_rendezvous_are_refused():
    with pytest.raises(ValueError, match="MASTER_ADDR"):
        launch_world({"PMI_SIZE": "2", "PMI_RANK": "0", "PMI_LOCAL_RANK": "0"})


def test_mpi_ranks_without_a_local_rank_are_refused():
    with pytest.raises(ValueError, match="OMPI_COMM_WORLD_LOCAL_RANK"):
        launch_world({"OMPI_COMM_WORLD_SIZE": "2", "OMPI_COMM_WORLD_RANK": "1", **RENDEZVOUS})


def test_pals_pmix_ranks_take_the_world_size_of_the_job():
    environ = {"WORLD_SIZE": "24", "PALS_RANKID": "13", "PALS_LOCAL_RANKID": "1", **RENDEZVOUS}
    assert launch_world(environ) == 24
    assert (environ["RANK"], environ["LOCAL_RANK"]) == ("13", "1")


@pytest.mark.parametrize("extra", [{"PALS_RANKID": "3", "PALS_LOCAL_RANKID": "3"},
                                   {"PALS_RANKID": "0", "PALS_LOCAL_RANKID": "0", "PALS_LOCAL_SIZE": "12"}])
def test_pals_ranks_without_a_world_size_are_refused(extra):
    with pytest.raises(ValueError, match="WORLD_SIZE"):
        launch_world({**extra, **RENDEZVOUS})
