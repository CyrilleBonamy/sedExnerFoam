/*---------------------------------------------------------------------------*\
Copyright (C) 2022 Matthias Renaud, Cyrille Bonamy, Julien Chauchat
                   and contributors

License
    This file is part of sedExnerFoam.

    sedExnerFoam is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    sedExnerFoam is distributed in the hope that it will be useful, but WITHOUT
    ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
    FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
    for more details.

    You should have received a copy of the GNU General Public License
    along with sedExnerFoam.  If not, see <http://www.gnu.org/licenses/>.

Description
    Base class of the bedload models (run-time selection on the 'type'
    entry of bedloadProperties/bedloadModel). A model returns the
    dimensionless flux qb* and the saturated bedload is
        qsat = sqrt((rhoS/rhoF - 1) g dS^3) * qb*(shields, critShields)
    oriented along the Shields vector (Einstein number, einsteinNumber()).

    Options of the bedloadModel dictionary handled here:
        coefShields     multiplies the Shields number (default 1)
        slopeCorrection on/off (default off): qsat is computed with
                        shields - gamma*gradZb, and set to zero below
                        threshold (|shields| < critShields)
        gamma           slope correction coefficient (default 0.1)
        avalanche       on/off (default on): builds avalancheVinent

\*---------------------------------------------------------------------------*/
#ifndef bedloadModel_H
#define bedloadModel_H

#include "dictionary.H"
#include "volFields.H"
#include "areaFields.H"
#include "dimensionedTypes.H"
#include "runTimeSelectionTables.H"
#include "avalancheVinent.H"

namespace Foam
{
namespace bedloadModels
{

class bedloadModel
{

protected:

    //- dictionary containing parameters fro bedloadModel
    const dictionary& dict_;

    //- model name
    word modelName_;

    //- Coefficient of proportionality to amplify/reduce Shields number
    scalar coefShields_;

    //- true if avalanche is on
    bool avalanche_;

    //- Pointer to model for avalanche
    // bedload due slope exceeding angle of repose
    autoPtr<avalancheVinent> avalancheModel_;

    //- true if slope correction on Shields is applied
    bool slopeCorr_;

    //- coefficient for slope correction
    scalar gamma_;


public:

    //- Runtime type information
    TypeName("bedloadModel");
    
    // Declare runtime constructor selection table
    declareRunTimeSelectionTable
    (
        autoPtr,
        bedloadModel,
        dictionary,
        (
            const dictionary& dict
        ),
        (dict)
    );

    //- Constructor
    bedloadModel
    (
        const dictionary& dict
    );

    // Selectors
    static autoPtr<bedloadModel> New
    (
        const dictionary& dict
    );

    //- Destructor
    virtual ~bedloadModel();


    // Member functions

    //- Compute bedload from base Shields and sediment properties
    tmp<areaVectorField> qb
    (
        const areaVectorField& shields,
        const areaScalarField& critShields,
        const areaVectorField& gradZb,
        const dimensionedScalar& rhoS,
        const dimensionedScalar& rhoF,
        const dimensionedScalar& g,
        const dimensionedScalar& dS,
        const dimensionedScalar& nuF
    ) const;

    //- Compute bedload from base Shields and sediment properties
    virtual tmp<areaVectorField> getQb
    (
        const areaVectorField& shields,
        const areaScalarField& critShields,
        const dimensionedScalar& rhoS,
        const dimensionedScalar& rhoF,
        const dimensionedScalar& g,
        const dimensionedScalar& dS,
        const dimensionedScalar& nuF
    ) const = 0;

    // compute and return the Einstein number
    dimensionedScalar einsteinNumber
    (
        const dimensionedScalar& rhoS,
        const dimensionedScalar& rhoF,
        const dimensionedScalar& g,
        const dimensionedScalar& dS
    ) const;

    //- Coefficient to amplify Shields number
    scalar coefShields() const;

    //- Return true if avalanche is on
    bool avalanche() const;

    //- Return true if slope correction on Shields is applied
    bool slopeCorrection() const;

    //- Return avalanche related bedload
    tmp<vectorField> qbAvalanche
    (
        const scalarField& beta,
        const vectorField& slopeDir,
        const scalar& betaRep
    ) const;
};

}  // End namespace bedloadModels

}  // End namespace Foam

#endif
