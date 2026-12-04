/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     |
    \\  /    A nd           | www.openfoam.com
     \\/     M anipulation  |
-------------------------------------------------------------------------------
    Copyright (C) 2011-2017 OpenFOAM Foundation
-------------------------------------------------------------------------------
License
    This file is part of OpenFOAM.

    OpenFOAM is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    OpenFOAM is distributed in the hope that it will be useful, but WITHOUT
    ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
    FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
    for more details.

    You should have received a copy of the GNU General Public License
    along with OpenFOAM.  If not, see <http://www.gnu.org/licenses/>.

Application
    sedExnerFoam

Group
    grpBasicSolvers

Description
    Incompressible turbulent flow (PIMPLE, ALE moving mesh) coupled with
    suspended load transport, bedload transport on a finite-area mesh of
    the bed, and bed evolution through the Exner equation.
    See doc/governingEq.doc for the equations and doc/input.doc for the
    input keywords.

    Order of operations in one time step (file names are the includes):

    deltaT: CourantNo + bedCourantNo (dH of the previous step) + setDeltaT,
            or setRDeltaT in LTS mode
    ++runTime
    PIMPLE outer loop (k = 1..nOuterCorrectors)
    |  k = 1: storeBedState    save Cs, qb and the bed displacement at t
    |                          (every iteration restarts from them),
    |                          zbIter = 0
    |  k = 1 or moveMeshOuterCorrectors:
    |      mesh.controlledUpdate()  moves the mesh to the displacement set
    |                               by meshMove at the previous iteration
    |      correctPhiBed, HsedBed update (rigidBed)
    |  UEqn, pEqn loop, turbulence->correct()
    |  if sedimentBed:
    |      qb <- qbStart
    |      bedShearStress      resets dVsed and phiqbProj, slope, Shields
    |      bedload             critShields, qsat, saturation -> qb,
    |                          sedimAvalanche -> qav
    |  if suspension:
    |      Cs <- CsStart (MULES on, k > 1)
    |      CsEqn               diffusivity, erosion E, Cs transport, Ws
    |  if sedimentBed:
    |      exnerEqn
    |          balanceBedload      phiqbProj, dVsed += -div(qb + qav)
    |          erosionDeposition   dVsed += (D - E) S  (suspension on)
    |          dH from dVsed (ABorder), filterExner, zbRelax / zbTol
    |          meshMove            bed point displacement = start + dH
    |          checkCellInversion  warning only
    write: finite-area fields mapped to volume fields (shieldsVf, qbVf...)

    Fields shared between files are created in createFields.H and
    createFaFields.H (mostly as autoPtr, accessed with .ref()).

    Main assumptions of the current implementation:
    - bed displacement along eg only (vertical);
    - Exner balance on the horizontal projection of the faMesh;
    - most bed loops use the fvPatch face index as faMesh face index,
      which holds for a single bed patch only;
    - saturation type implicit1D: 1D along x, serial runs only.

\*---------------------------------------------------------------------------*/
//    \heading Required fields
//    \plaintable
//        U, p    | Velocity [m/s], kinematic pressure [m2/s2]
//        Cs, Ws  | Suspended volume fraction [-], settling velocity [m/s]
//                | (suspension on)
//        finite-area/qb | Bedload flux [m2/s] (sedimentBed on)
//        pointDisplacementz or pointDisplacement | Mesh motion field
//                | (bedMotion on)
//        \<turbulence fields\> | As required by user selection
//    \endplaintable


#include "fvCFD.H"
#include "faCFD.H"
#include "CMULES.H"
#include "dynamicFvMesh.H"
#include "meshTools.H"
#include "singlePhaseTransportModel.H"
#include "turbulentTransportModel.H"
#include "pimpleControl.H"
#include "CorrectPhi.H"
#include "fvOptions.H"
#include "localEulerDdtScheme.H"
#include "unitConversion.H"
#include "fvcSmooth.H"
#include "primitivePatchInterpolation.H"
#include "pointMesh.H"
#include "pointPatchField.H"
#include "wallDist.H"

#include "MatrixTools.H"
#include "LUscalarMatrix.H"

#include "settlingModel.H"
#include "criticalShieldsModel.H"
#include "bedloadModel.H"
#include "sedimentBed.H"
#include "projectedFaMesh.H"
#include "filter.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

int main(int argc, char *argv[])
{
    argList::addNote
    (
        "Scalar transport and incompressible turbulent flow solver."
    );

    #include "postProcess.H"
    #include "addCheckCaseOptions.H"
    #include "setRootCaseLists.H"
    #include "createTime.H"
    #include "createDynamicFvMesh.H"
    #include "initContinuityErrs.H"
    #include "createDyMControls.H"
    #include "createFields.H"
    #include "createFaFields.H"
    #include "createUfIfPresent.H"
    #include "CourantNo.H"
    #include "setInitialDeltaT.H"

    turbulence->validate();

    if (not LTS)
    {
        #include "CourantNo.H"
        #include "setInitialDeltaT.H"
    }

    // * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
    // PIMPLE <-> Exner sub-iteration state
    vectorField qbStart;    // bedload at the beginning of the time step
    scalarField CsStart;
    scalarField dispVals0;  // bed points displacement at the beginning of
                            // the time step
    scalarField dHiter;     // bed level increment of previous sub-iteration
    label zbIter = 0;       // sub-iteration counter within the time step

    if
    (
        bed.exist() && bed.bedMotion() && not moveMeshOuterCorrectors
     && pimple.dict().getOrDefault<label>("nOuterCorrectors", 1) > 1
    )
    {
        WarningInFunction
            << "PIMPLE/nOuterCorrectors > 1 but moveMeshOuterCorrectors is "
            << "off: the mesh only moves at the first outer iteration, so "
            << "the flow never sees the bed updated by the sub-iterations."
            << endl;
    }

    Info<< "\nStarting time loop\n" << endl;

    while (runTime.run())
    {
        #include "readDyMControls.H"

        // PIMPLE <-> Exner sub-iteration controls
        const scalar zbRelax
        (
            pimple.dict().getOrDefault<scalar>("zbRelax", 1.0)
        );
        const scalar zbTol
        (
            pimple.dict().getOrDefault<scalar>("zbTol", 1e-6)
        );
        if (zbRelax <= 0 || zbRelax > 1)
        {
            FatalErrorInFunction
                << "PIMPLE/zbRelax must be in ]0, 1], got " << zbRelax
                << exit(FatalError);
        }

        if (LTS)
        {
            #include "setRDeltaT.H"
        }
        else
        {
            #include "CourantNo.H"
            #include "bedCourantNo.H"
            #include "setDeltaT.H"

            runTime.setDeltaT(min(runTime.deltaTValue(), deltaTBed));
            Info << "deltaT (after bed motion constraint) = "
                 << runTime.deltaTValue() << " s" << endl;
        }

        ++runTime;

        Info<< "Time = " << runTime.timeName() << nl << endl;

        // --- Pressure-velocity PIMPLE corrector loop
        while (pimple.loop())
        {
            if (pimple.firstIter())
            {
                // must come before the first mesh update
                #include "storeBedState.H"
            }

            if (pimple.firstIter() || moveMeshOuterCorrectors)
            {
                // Do any mesh changes
                mesh.controlledUpdate();

                if (mesh.changing())
                {
                    MRF.update();

                    if (correctPhi)
                    {
                        // Calculate absolute flux
                        // from the mapped surface velocity
                        phi = mesh.Sf() & Uf();

                        #include "correctPhiBed.H"

                        // Make the flux relative to the mesh motion
                        fvc::makeRelative(phi, U);
                    }

                    if (checkMeshCourantNo)
                    {
                        #include "meshCourantNo.H"
                    }
                    if (bed.rigidBed())
                    {
                        areaVectorField& rigidBed = rigidBedPtr.ref();
                        areaScalarField& HsedBed = HsedBedPtr.ref();

                        HsedBed =
                            (
                                rigidBed
                                - bed.aMesh().areaCentres()
                            ) & (g/mag(g)).value();

                        Info << "width of sediment layer, max: "
                            << max(HsedBed).value() << " m, min: "
                            << min(HsedBed).value() << " m, mean: "
                            << average(HsedBed).value() << endl;
                    }
                }
            }

            #include "UEqn.H"

            // --- Pressure corrector loop
            while (pimple.correct())
            {
                #include "pEqn.H"
            }

            if (pimple.turbCorr())
            {
                laminarTransport.correct();
                turbulence->correct();
            }

            // --- Sediment transport and bed evolution, evaluated at every
            //     outer iteration: flow -> bed shear stress -> bedload,
            //     suspension -> Exner -> bed displacement -> new mesh at the
            //     next outer iteration (moveMeshOuterCorrectors).
            if (bed.exist())
            {
                // bedload saturation is an evolution equation from qb(t):
                // restart from the value at the beginning of the time step
                areaVectorField& qbRestart = qbPtr.ref();
                qbRestart.primitiveFieldRef() = qbStart;
                qbRestart.correctBoundaryConditions();

                #include "bedShearStress.H"

                #include "bedload.H"
            }

            if (switchSuspension=="on")
            {
                if (switchMULES=="on" && not pimple.firstIter())
                {
                    volScalarField& CsRestart = CsPtr.ref();
                    CsRestart.primitiveFieldRef() = CsStart;
                    CsRestart.correctBoundaryConditions();
                }
                #include "CsEqn.H"
            }

            if (bed.exist())
            {
                #include "exnerEqn.H"
                //#include "balanceMass.H"
            }
        }

        if (runTime.writeTime())
        {
            if (bed.exist())
            {
                areaVectorField& shields = shieldsPtr.ref();
                areaScalarField& critShields = critShieldsPtr.ref();
                areaVectorField& qsat = qsatPtr.ref();
                areaVectorField& qav = qavPtr.ref();
                areaVectorField& qb = qbPtr.ref();
                areaScalarField& beta = betaPtr.ref();

                // map areaFields to volFields for vizualisation
                bed.vsm.ref().mapToVolume
                    (
                        shields,
                        shieldsVf.boundaryFieldRef()
                    );
                bed.vsm.ref().mapToVolume
                    (
                        critShields,
                        critShieldsVf.boundaryFieldRef()
                    );
                bed.vsm.ref().mapToVolume
                    (
                        qsat,
                        qsatVf.boundaryFieldRef()
                    );
                bed.vsm.ref().mapToVolume
                    (
                        qav,
                        qavVf.boundaryFieldRef()
                    );
                bed.vsm.ref().mapToVolume
                    (
                        qb,
                        qbVf.boundaryFieldRef()
                    );
                bed.vsm.ref().mapToVolume
                    (
                        beta,
                        betaVf.boundaryFieldRef()
                    );
            }
            runTime.write();

            runTime.printExecutionTime(Info);
        }
    }

    Info<< "End\n" << endl;

    return 0;
}


// ************************************************************************* //
